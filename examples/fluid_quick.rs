//! One whole step of the fluid in 64-bit and in 32-bit floating point beside the crate's step in fixed point: the
//! same method for a block of particles on one flat floor without friction, from recorded steps.
//!
//! Only `+ - * /` and the square root are used, which are rounded alike on every target. The pairs are always taken in
//! the order of their two numbers and those farther than the kernel are left out before any sum, so the bits do not
//! depend on when the list of near pairs was made.
//!
//! Arguments: the recording. Prints how far one step, and a run, get from the fixed-point ones, the time of both on
//! the same machine, the time of each part, and a digest of the ends.
use alice_physics_core::fluid::{Fluid, FluidConfig, FrictionCoefficient};
use alice_physics_core::math::{Fix128, QuatFix, Vec3Fix};
use alice_physics_core::sdf_collider::{ClosureSdf, SdfCollider};
use alice_physics_core::tally::{WAY, WORK};
use std::sync::atomic::Ordering::Relaxed;
use std::time::Instant;

const HEAD: usize = 8 + 8 * WORK.len();
const STATE: usize = N * 96;
const ROW: usize = HEAD + STATE + 8;
#[path = "quick_step/mod.rs"]
mod quick_step;
use quick_step::{narrow, wide, Scene, N, PARTS};

fn word(b: &[u8]) -> u64 {
    u64::from_le_bytes(b.try_into().expect("8 bytes"))
}
fn vectors(b: &[u8]) -> Vec<Vec3Fix> {
    let one = |b: &[u8]| Fix128 {
        hi: word(&b[..8]) as i64,
        lo: word(&b[8..16]),
    };
    b.chunks_exact(48)
        .map(|v| Vec3Fix::new(one(v), one(&v[16..]), one(&v[32..])))
        .collect()
}
fn doubles(v: &[Vec3Fix]) -> Vec<[f64; 3]> {
    v.iter()
        .map(|p| [p.x.to_f64(), p.y.to_f64(), p.z.to_f64()])
        .collect()
}
/// what was done to the speeds between two steps (the scene's own settling, the hand)
fn between(ended: &[Vec3Fix], begins: &[Vec3Fix]) -> Vec<[f64; 3]> {
    doubles(
        &ended
            .iter()
            .zip(begins)
            .map(|(a, b)| *b - *a)
            .collect::<Vec<_>>(),
    )
}
fn fix(v: [f64; 3]) -> Vec3Fix {
    Vec3Fix::new(
        Fix128::from_f64(v[0]),
        Fix128::from_f64(v[1]),
        Fix128::from_f64(v[2]),
    )
}
fn apart(a: &[[f64; 3]], b: &[[f64; 3]]) -> f64 {
    let far = |(a, b): (&[f64; 3], &[f64; 3])| {
        (0..3)
            .map(|c| (a[c] - b[c]) * (a[c] - b[c]))
            .sum::<f64>()
            .sqrt()
    };
    a.iter().zip(b).map(far).fold(0.0, f64::max)
}

/// Height of the middle, highest centre, half width, farthest particle from the middle (cm), groups of particles
/// linked by less than the kernel, and the density of the block's inner half against rest
fn shape(p: &[[f64; 3]], h: f64, mass: f64) -> [f64; 6] {
    let n = p.len() as f64;
    let mid = [0, 1, 2].map(|c| p.iter().map(|p| p[c]).sum::<f64>() / n);
    let far =
        |a: &[f64; 3], b: &[f64; 3]| (0..3).map(|c| (a[c] - b[c]) * (a[c] - b[c])).sum::<f64>();
    let side = |p: &[f64; 3]| ((p[0] - mid[0]).powi(2) + (p[2] - mid[2]).powi(2)).sqrt();
    let mut seen = vec![false; p.len()];
    let mut groups = 0;
    for s in 0..p.len() {
        if seen[s] {
            continue;
        }
        groups += 1;
        seen[s] = true;
        let mut open = vec![s];
        while let Some(a) = open.pop() {
            for b in 0..p.len() {
                if !seen[b] && far(&p[a], &p[b]) < h * h {
                    seen[b] = true;
                    open.push(b);
                }
            }
        }
    }
    let w = 315.0 / (64.0 * std::f64::consts::PI * h.powi(9));
    let mut dense: Vec<f64> = p
        .iter()
        .map(|a| {
            p.iter()
                .map(|b| (h * h - far(a, b)).max(0.0).powi(3))
                .sum::<f64>()
                * w
                * mass
                / 1000.0
        })
        .collect();
    dense.sort_by(f64::total_cmp);
    [
        mid[1] * 100.0,
        p.iter().map(|p| p[1]).fold(0.0, f64::max) * 100.0,
        p.iter().map(side).fold(0.0, f64::max) * 100.0,
        p.iter().map(|p| far(p, &mid).sqrt()).fold(0.0, f64::max) * 100.0,
        f64::from(groups),
        dense[dense.len() / 2..].iter().sum::<f64>() / (dense.len() - dense.len() / 2) as f64,
    ]
}

#[derive(Default)]
struct Times {
    fixed: Vec<f64>,
    wide: Vec<f64>,
    narrow: Vec<f64>,
    parts: [[f64; PARTS.len()]; 2],
    pairs: usize,
}
impl Times {
    fn say(&mut self, name: &str) {
        for (what, v) in [
            ("fixed", &mut self.fixed),
            ("double", &mut self.wide),
            ("single", &mut self.narrow),
        ] {
            if v.is_empty() {
                continue;
            }
            v.sort_by(f64::total_cmp);
            println!(
                "TIME {name} {what} steps {} ms median {:.5} p95 {:.5} mean {:.5}",
                v.len(),
                v[v.len() / 2],
                v[v.len() * 95 / 100],
                v.iter().sum::<f64>() / v.len() as f64
            );
        }
        let n = self.wide.len() as f64;
        for (what, parts) in ["double", "single"].iter().zip(&self.parts) {
            print!("PART {name} {what} us");
            for (part, ms) in PARTS.iter().zip(parts) {
                print!(" {part} {:.2}", ms * 1000.0 / n);
            }
            println!(" unordered_pairs_in_4_passes {:.1}", self.pairs as f64 / n);
        }
    }
}

struct Both {
    laws: (wide::Law, narrow::Law),
    wide: [wide::Body; 3],
    missed: [usize; 3],
    narrow: [narrow::Body; 2],
    digest: [u64; 2],
}
impl Both {
    fn set(&mut self, x: &[[f64; 3]], v: &[[f64; 3]]) {
        self.wide.iter_mut().for_each(|b| b.set(x, v));
        self.narrow.iter_mut().for_each(|b| b.set(x, v));
    }
    /// one step of each, the first body without clocks, the second with
    fn step(&mut self, times: &mut Times) {
        let begin = Instant::now();
        self.wide[0].step::<false, false>(&self.laws.0);
        times.wide.push(begin.elapsed().as_nanos() as f64 / 1e6);
        let begin = Instant::now();
        self.narrow[0].step::<false, false>(&self.laws.1);
        times.narrow.push(begin.elapsed().as_nanos() as f64 / 1e6);
        self.wide[1].step::<true, false>(&self.laws.0);
        self.wide[2].step::<false, true>(&self.laws.0);
        self.missed[0] += self.wide[2].missed;
        self.missed[1] += self.wide[2].pairs;
        self.missed[2] = self.missed[2].max(self.wide[2].missed);
        self.narrow[1].step::<true, false>(&self.laws.1);
        for (sum, of) in times
            .parts
            .iter_mut()
            .zip([&self.wide[1].spent, &self.narrow[1].spent])
        {
            for (s, o) in sum.iter_mut().zip(of) {
                *s += o;
            }
        }
        times.pairs += self.wide[0].pairs;
        self.digest[0] = self.wide[0].digest(self.digest[0]);
        self.digest[1] = self.narrow[0].digest(self.digest[1]);
        assert_eq!(
            self.wide[0].digest(0),
            self.wide[1].digest(0),
            "the clocks changed the bits"
        );
        assert_eq!(
            self.narrow[0].digest(0),
            self.narrow[1].digest(0),
            "the clocks changed the bits"
        );
    }
    /// the hand's change of the speeds
    fn pull(&mut self, dv: &[[f64; 3]]) {
        for (i, dv) in dv.iter().enumerate() {
            for c in 0..3 {
                self.wide.iter_mut().for_each(|b| b.v[i][c] += dv[c]);
                self.narrow
                    .iter_mut()
                    .for_each(|b| b.v[i][c] += dv[c] as f32);
            }
        }
    }
}

#[allow(clippy::too_many_lines)]
fn main() {
    let file = std::env::args().nth(1).expect("the recording");
    let all = std::fs::read(file).expect("read");
    assert!(!all.is_empty() && all.len() % ROW == 0, "whole rows");
    let rows: Vec<&[u8]> = all.chunks_exact(ROW).collect();
    let states: Vec<Vec<Vec3Fix>> = rows
        .iter()
        .map(|r| vectors(&r[HEAD..HEAD + STATE]))
        .collect();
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
    let floor = SdfCollider::new_static(
        Box::new(ClosureSdf::new(|_, y, _| y, |_, _, _| (0.0, 1.0, 0.0))),
        Vec3Fix::ZERO,
        QuatFix::IDENTITY,
    )
    .expect("a field without walls");
    let side = 0.265 + 4.5;
    let mut fluid = Fluid::new(states[0][..N].to_vec(), config)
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
    let (sum, lo, inv, dims, nodes) = fluid.trial_parts();
    let (kernel, mass) = (h.to_f64(), fluid.config.particle_mass.to_f64());
    let scene = Scene {
        h: kernel,
        mass,
        rho: fluid.config.rest_density.to_f64(),
        floor: fluid.config.epsilon.to_f64() * sum,
        viscosity: fluid.config.viscosity.to_f64(),
        tension: fluid.config.surface_tension.to_f64(),
        pull: fluid.config.gravity.y.to_f64(),
        lo,
        inv,
        dims,
        nodes,
    };
    let mut quick = Both {
        laws: (wide::Law::new(&scene), narrow::Law::new(&scene)),
        wide: [wide::Body::new(), wide::Body::new(), wide::Body::new()],
        missed: [0; 3],
        narrow: [narrow::Body::new(), narrow::Body::new()],
        digest: [0xcbf2_9ce4_8422_2325; 2],
    };
    drop(scene);
    let fixed_step = |fluid: &mut Fluid, way: usize| {
        WAY.store(way, Relaxed);
        let begin = Instant::now();
        fluid.step(Fix128::from_ratio(1, 60)).expect("no walls");
        begin.elapsed().as_nanos() as f64 / 1e6
    };

    // 1. the settling and then rest, on their own, from the same first places
    assert!(
        rows[..600].iter().all(|r| r[0] == b's') && rows[600][0] != b's',
        "the settling"
    );
    fluid.positions.copy_from_slice(&states[0][..N]);
    fluid.velocities.copy_from_slice(&states[0][N..]);
    quick.set(&doubles(&states[0][..N]), &doubles(&states[0][N..]));
    let (mut settling, mut rest) = (Times::default(), Times::default());
    let mut shapes = [[0.0; 6]; 4];
    let mut most_groups = [0.0_f64; 4];
    let mut compared = 0;
    for n in 1..=2400usize {
        let times = if n > 600 { &mut rest } else { &mut settling };
        let ms = fixed_step(&mut fluid, usize::from(n % 20 != 0));
        if n % 20 == 0 {
            times.fixed.push(ms);
        }
        quick.step(times);
        let places = [
            doubles(&fluid.positions),
            quick.wide[0].places(),
            quick.narrow[0].places(),
            quick.wide[2].places(),
        ];
        if n < 600 {
            assert!(
                fluid.positions == states[n][..N],
                "step {n}: the recorded settling"
            );
            compared += 1;
            quick.pull(&between(&fluid.velocities, &states[n][N..]));
            fluid.velocities.copy_from_slice(&states[n][N..]);
        }
        if [1, 2, 3, 5, 10, 20, 30, 60, 120, 300, 600, 1200, 2400].contains(&n) {
            println!(
                "APART settling step {n} double_again {:e} m double {:e} m single {:e} m",
                apart(&places[0], &places[3]),
                apart(&places[0], &places[1]),
                apart(&places[0], &places[2])
            );
        }
        for k in 0..4 {
            let of = shape(&places[k], kernel, mass);
            most_groups[k] = most_groups[k].max(of[4]);
            if n > 1200 {
                for (s, o) in shapes[k].iter_mut().zip(of) {
                    *s += o / 1200.0;
                }
            }
        }
    }
    for ((name, of), most) in ["fixed", "double", "single", "double_again"]
        .iter()
        .zip(&shapes)
        .zip(most_groups)
    {
        println!(
            "SHAPE rest {name} mean over steps 1201 to 2400: middle_cm {:.4} top_cm {:.4} half_width_cm {:.4} reach_cm {:.4} groups {:.3} inner_density {:.5} most_groups_ever {most}",
            of[0], of[1], of[2], of[3], of[4], of[5]
        );
    }

    // 2. the two arms with the hand's recorded changes of speed, begun again from the recorded places every 60 steps
    let low = |v: &[Vec3Fix]| v[..N].iter().map(|p| p.y.to_f64()).fold(f64::MAX, f64::min);
    let sinks = |v: &[Vec3Fix]| v[N..].iter().map(|p| p.y.to_f64()).sum::<f64>() < 0.0;
    let mut groups = vec![("settling", settling), ("rest", rest)];
    for (arm, landing, other) in [
        (b'p', "landing_hard", "other_hard"),
        (b'5', "landing_soft", "other_soft"),
    ] {
        let of: Vec<usize> = (0..rows.len()).filter(|&k| rows[k][0] == arm).collect();
        assert!(
            of.len() > 600 && of[of.len() - 1] - of[0] + 1 == of.len(),
            "a whole arm"
        );
        let touches: Vec<usize> = of[1..]
            .iter()
            .copied()
            .filter(|&k| low(&states[k]) < 0.01 && low(&states[k - 1]) >= 0.01 && sinks(&states[k]))
            .collect();
        let (mut on, mut off) = (Times::default(), Times::default());
        let mut far = [[0.0_f64; 60]; 3];
        // the first step of every beginning: how many, the deepest centre, the largest distance, and by how much a
        // distance passes the half unit of a 32-bit depth, which the step in fixed point leaves at the floor
        let (mut begun, mut deepest, mut farthest, mut past) = (0, 0.0_f64, 0.0_f64, f64::MIN);
        for (n, &k) in of[..of.len() - 1].iter().enumerate() {
            if n % 60 == 0 {
                quick.set(&doubles(&states[k][..N]), &doubles(&states[k][N..]));
            }
            fluid.positions.copy_from_slice(&states[k][..N]);
            fluid.velocities.copy_from_slice(&states[k][N..]);
            let times = if touches.iter().any(|t| (*t..*t + 20).contains(&k)) {
                &mut on
            } else {
                &mut off
            };
            let ms = fixed_step(&mut fluid, usize::from(n % 4 != 0));
            if n % 4 == 0 {
                times.fixed.push(ms);
            }
            assert!(
                fluid.positions == states[k + 1][..N],
                "step {k}: the recorded places"
            );
            compared += 1;
            quick.step(times);
            let places = doubles(&fluid.positions);
            if n % 60 == 0 {
                let (depth, d) = (
                    quick.wide[0].deepest,
                    apart(&places, &quick.wide[0].places()),
                );
                let power = f64::from_bits(depth.to_bits() & 0x7FF0_0000_0000_0000);
                begun += 1;
                deepest = deepest.max(depth);
                farthest = farthest.max(d);
                past = past.max(d - power / 16_777_216.0);
            }
            far[0][n % 60] = far[0][n % 60].max(apart(&places, &quick.wide[0].places()));
            far[1][n % 60] = far[1][n % 60].max(apart(&places, &quick.narrow[0].places()));
            far[2][n % 60] = far[2][n % 60].max(apart(&places, &quick.wide[2].places()));
            quick.pull(&between(&fluid.velocities, &states[k + 1][N..]));
        }
        for n in [1, 2, 3, 5, 10, 20, 30, 60] {
            println!(
                "APART {landing} and {other} after {n} steps, the largest of all beginnings: double_again {:e} m double {:e} m single {:e} m",
far[2][n - 1],
                far[0][n - 1],
                far[1][n - 1]
            );
        }
        println!(
            "FLOOR {landing} and {other}: beginnings {begun} deepest_m {deepest:e} apart_m {farthest:e} past_the_half_unit_m {past:e}"
        );
        println!(
            "NEAR missed {} pairs, {} counted in the passes, at most {} missed in a step",
            quick.missed[0], quick.missed[1], quick.missed[2]
        );
        groups.push((landing, on));
        groups.push((other, off));
    }
    for (name, times) in &mut groups {
        times.say(name);
    }
    println!(
        "LISTS made {} in {} steps",
        quick.wide[0].lists(),
        2400 + rows.len() - 600 - 2
    );
    println!(
        "DIGEST double {:016x} single {:016x}",
        quick.digest[0], quick.digest[1]
    );
    assert!(compared > 1000, "compared {compared}");
    println!("SAME fixed places in {compared} steps");
}
