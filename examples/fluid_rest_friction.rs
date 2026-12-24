//! Whether a settled body of fluid with friction at the floor comes to rest, and what a reset of
//! all velocities does to it.
//!
//! A pull toward the centre is written into the velocities from outside. Every row is driven
//! substep by substep, as calls of one substep each; `CONTROL` first shows that this gives the
//! same bits as one call with all substeps, otherwise the run stops.
//!
//! `WIN` rows, one per 0.5 s: `u_step`, the largest distance moved in a step over its width;
//! `u_sub`, the same per substep; `shift_mm`, the largest distance from the start of the window;
//! `watch` 1 when `u_sub` <= 0.02 m/s and the shift <= 1 mm. Then the fastest particle: its
//! index, whether it was the fastest of the window before, where it started (`floor`, `surface`,
//! `inside`) and its density over the rest density, next to the mean over all particles.
//!
//! `PAIR` rows: `K6`, the median shift of 6 windows that start with a reset less the median of
//! the same windows without one, for the pull written once per step and spread over the substeps.
//! The rows without friction (`decides 1`) answer whether the way the pull is written causes the
//! push; the same rows with friction stand beside them and decide nothing.
//!
//! Author: Moroya Sakamoto

use alice_physics_core::fluid::{Fluid, FluidConfig, FrictionCoefficient};
use alice_physics_core::math::{Fix128, QuatFix, Vec3Fix};
use alice_physics_core::sdf_collider::{ClosureSdf, SdfCollider};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;

/// steps per second
const RATE: i64 = 60;
/// settling time before the resets of the pair, in windows of 0.5 s
const SETTLED: usize = 34;

#[derive(Clone, Copy, Debug, PartialEq)]
enum Resets {
    Never,
    /// at the start of this window
    Once(usize),
    /// at the start of this window and of the five after it
    Six(usize),
}

#[derive(Clone, Copy)]
struct Scene {
    name: &'static str,
    /// lattice cells, x y z
    cells: [i64; 3],
    /// spacing in units of 0.1 mm
    spacing: i64,
    confined: bool,
    /// viscosity in tenths
    viscosity: i64,
    /// coefficient of friction in tenths
    friction: i64,
    /// acceleration to the centroid per metre (1/s^2); 55 % of it in the vertical
    pull: i64,
    /// the pull in equal parts before every substep, else whole before the first
    spread: bool,
    substeps: usize,
    iterations: usize,
    windows: usize,
    resets: Resets,
}

fn length(v: Vec3Fix) -> f64 {
    let (x, y, z) = (v.x.to_f64(), v.y.to_f64(), v.z.to_f64());
    (x * x + y * y + z * z).sqrt()
}

const PARTS: [&str; 3] = ["floor", "surface", "inside"];

/// index into `PARTS` of every particle
fn parts(positions: &[Vec3Fix], spacing: f64) -> Vec<usize> {
    let p: Vec<[f64; 3]> = positions
        .iter()
        .map(|p| [p.x.to_f64(), p.y.to_f64(), p.z.to_f64()])
        .collect();
    let reach = 4.0 * spacing * spacing;
    p.iter()
        .map(|a| {
            if a[1] < spacing {
                return 0;
            }
            let (mut sum, mut count) = ([0.0; 3], 0.0);
            for b in &p {
                let d = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
                if d[0] * d[0] + d[1] * d[1] + d[2] * d[2] < reach {
                    count += 1.0;
                    for (s, d) in sum.iter_mut().zip(d) {
                        *s += d;
                    }
                }
            }
            // `count` holds the particle itself
            let off = (sum[0] * sum[0] + sum[1] * sum[1] + sum[2] * sum[2]).sqrt();
            if count < 2.0 || off / (count - 1.0) > 0.375 * spacing {
                1
            } else {
                2
            }
        })
        .collect()
}

fn build(scene: &Scene, substeps: usize) -> Fluid {
    let s = Fix128::from_ratio(scene.spacing, 10_000);
    let n = |k: i64| Fix128::from_int(k) * s;
    let h = n(2);
    let rho = Fix128::from_int(1000);
    let mut config = FluidConfig {
        kernel_radius: h,
        rest_spacing: s,
        particle_mass: FluidConfig::lattice_mass(rho, h, s),
        substeps,
        iterations: scene.iterations,
        viscosity: Fix128::from_ratio(scene.viscosity, 10),
        gravity: Vec3Fix::new(Fix128::ZERO, Fix128::from_ratio(-76, 10), Fix128::ZERO),
        ..FluidConfig::default()
    };
    if !scene.confined {
        config.vorticity_strength = Fix128::ZERO;
    }
    let half = s.half();
    let [a, b, c] = scene.cells;
    let block = Fluid::new_block(
        Vec3Fix::new(half, half, half),
        // a quarter of a spacing beyond the last row, so that no row is lost to rounding
        Vec3Fix::new(n(a) - half.half(), n(b) - half.half(), n(c) - half.half()),
        s,
        config,
    );
    assert_eq!(
        block.particle_count() as i64,
        a * b * c,
        "the whole lattice"
    );
    let floor = SdfCollider::new_static(
        Box::new(ClosureSdf::new(|_, y, _| y, |_, _, _| (0.0, 1.0, 0.0))),
        Vec3Fix::ZERO,
        QuatFix::IDENTITY,
    )
    .expect("a field without walls");
    let far = n(12);
    let mut fluid = block
        .with_sdf_body(
            floor,
            Vec3Fix::new(-far, -n(3), -far),
            Vec3Fix::new(far + n(a), n(4), far + n(c)),
        )
        .expect("the field has no walls");
    let mu =
        FrictionCoefficient::new(Fix128::from_ratio(scene.friction, 10)).expect("not negative");
    assert!(fluid.set_body_friction(0, mu));
    fluid
}

/// adds the pull of the time `dt` to the velocities
fn pull(fluid: &mut Fluid, strength: i64, dt: Fix128) {
    let sum = fluid.positions.iter().fold(Vec3Fix::ZERO, |a, p| a + *p);
    let mean = sum * (Fix128::ONE / Fix128::from_int(fluid.positions.len() as i64));
    let gain = Fix128::from_int(strength) * dt;
    let upright = gain * Fix128::from_ratio(55, 100);
    for (v, p) in fluid.velocities.iter_mut().zip(&fluid.positions) {
        v.x = v.x + (mean.x - p.x) * gain;
        v.y = v.y + (mean.y - p.y) * upright;
        v.z = v.z + (mean.z - p.z) * gain;
    }
}

/// one step as calls of one substep each; `after` runs after every call
fn step(fluid: &mut Fluid, scene: &Scene, mut after: impl FnMut(&Fluid)) {
    let dt = Fix128::from_ratio(1, RATE);
    let part = dt / Fix128::from_int(scene.substeps as i64);
    for k in 0..scene.substeps {
        if scene.spread {
            pull(fluid, scene.pull, part);
        } else if k == 0 {
            pull(fluid, scene.pull, dt);
        }
        fluid.step(part).expect("the solid has no walls");
        after(fluid);
    }
}

/// the pull once per step, stepped in parts and in one call: the same bits for two seconds,
/// with one reset in between
fn control(scene: Scene) {
    assert!(!scene.spread && scene.substeps > 1);
    let dt = Fix128::from_ratio(1, RATE);
    let mut parts = build(&scene, 1);
    let mut whole = build(&scene, scene.substeps);
    let start = whole.positions.clone();
    for k in 0..2 * RATE {
        if k == RATE {
            parts.velocities.fill(Vec3Fix::ZERO);
            whole.velocities.fill(Vec3Fix::ZERO);
        }
        step(&mut parts, &scene, |_| ());
        pull(&mut whole, scene.pull, dt);
        whole.step(dt).expect("the solid has no walls");
        assert_eq!(parts.positions, whole.positions, "step {k}");
        assert_eq!(parts.velocities, whole.velocities, "step {k}");
    }
    assert_ne!(start, whole.positions, "nothing moved");
    println!(
        "CONTROL n {} mu {:.1} equal bits over {} steps",
        start.len(),
        scene.friction as f64 / 10.0,
        2 * RATE
    );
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

/// returns the largest shift of every window (mm)
fn run(scene: &Scene) -> Vec<f64> {
    let mut fluid = build(scene, 1);
    let count = fluid.particle_count();
    let rho = fluid.config.rest_density.to_f64();
    let spacing = fluid.config.rest_spacing.to_f64();
    let mut shifts = Vec::new();
    let mut last_fastest = usize::MAX;
    for window in 0..scene.windows {
        let reset = match scene.resets {
            Resets::Never => false,
            Resets::Once(at) => window == at,
            Resets::Six(at) => (at..at + 6).contains(&window),
        };
        if reset {
            fluid.velocities.fill(Vec3Fix::ZERO);
        }
        let start = fluid.positions.clone();
        let part = parts(&start, spacing);
        let (mut u_step, mut u_sub, mut furthest) = (0.0_f64, 0.0_f64, 0.0_f64);
        let (mut fastest, mut dense) = (0, 0.0);
        for _ in 0..RATE / 2 {
            let before = fluid.positions.clone();
            let mut last = before.clone();
            let per_second = (RATE * scene.substeps as i64) as f64;
            step(&mut fluid, scene, |f| {
                for (i, (p, q)) in f.positions.iter().zip(&last).enumerate() {
                    let u = length(*p - *q) * per_second;
                    if u > u_sub {
                        u_sub = u;
                        fastest = i;
                        dense = f.densities[i].to_f64() / rho;
                    }
                }
                // the rule counts the distance from the start in every substep
                for (p, o) in f.positions.iter().zip(&start) {
                    furthest = furthest.max(length(*p - *o));
                }
                last.copy_from_slice(&f.positions);
            });
            for (p, q) in fluid.positions.iter().zip(&before) {
                u_step = u_step.max(length(*p - *q) * RATE as f64);
            }
        }
        let shift = furthest * 1000.0;
        let mean = fluid.densities.iter().map(|d| d.to_f64()).sum::<f64>() / (count as f64 * rho);
        println!(
            "WIN {} n {count} mu {:.1} visc {:.1} conf {} pull {} spread {} sub {} it {} {:?} t {:.1} \
             reset {} u_step {u_step:.5} u_sub {u_sub:.5} shift_mm {shift:.4} watch {} fastest \
             {fastest} same {} at {} rho_there {dense:.4} rho_mean {mean:.4}",
            scene.name,
            scene.friction as f64 / 10.0,
            scene.viscosity as f64 / 10.0,
            u8::from(scene.confined),
            scene.pull,
            u8::from(scene.spread),
            scene.substeps,
            scene.iterations,
            scene.resets,
            (window + 1) as f64 * 0.5,
            u8::from(reset),
            u8::from(u_sub <= 0.02 && shift <= 1.0),
            u8::from(fastest == last_fastest),
            PARTS[part[fastest]]
        );
        last_fastest = fastest;
        shifts.push(shift);
    }
    shifts
}

const SIZES: [([i64; 3], i64); 3] = [([14, 7, 11], 325), ([10, 5, 10], 420), ([10, 5, 5], 530)];

/// 60 s with one reset after 30 s
fn long((cells, spacing): ([i64; 3], i64)) -> Scene {
    Scene {
        name: "long",
        cells,
        spacing,
        confined: true,
        viscosity: 3,
        friction: 5,
        pull: 58,
        spread: false,
        substeps: 2,
        iterations: 2,
        windows: 120,
        resets: Resets::Once(60),
    }
}

fn long_rows() -> Vec<Scene> {
    let mut out = Vec::new();
    for size in [SIZES[0], SIZES[2]] {
        let base = long(size);
        out.push(base);
        out.push(Scene {
            friction: 0,
            ..base
        });
        // one cause at a time
        out.push(Scene {
            viscosity: 10,
            ..base
        });
        out.push(Scene {
            confined: false,
            ..base
        });
        out.push(Scene { pull: 29, ..base });
    }
    for size in [SIZES[1], SIZES[2]] {
        for iterations in [20, 40] {
            out.push(Scene {
                iterations,
                ..long(size)
            });
        }
    }
    for iterations in [2, 4] {
        out.push(Scene {
            viscosity: 10,
            substeps: 1,
            iterations,
            ..long(SIZES[2])
        });
    }
    out
}

/// for no friction and then 0.5, each of two sizes and each way to write the pull: no reset, one,
/// six in a row
fn pair_rows() -> Vec<Scene> {
    let mut out = Vec::new();
    for friction in [0, 5] {
        for size in [SIZES[0], SIZES[2]] {
            for spread in [false, true] {
                for resets in [Resets::Never, Resets::Once(SETTLED), Resets::Six(SETTLED)] {
                    out.push(Scene {
                        name: "pair",
                        friction,
                        spread,
                        windows: SETTLED + 6,
                        resets,
                        ..long(size)
                    });
                }
            }
        }
    }
    out
}

fn main() {
    let pairs = pair_rows();
    for size in [SIZES[0], SIZES[2]] {
        for friction in [0, 5] {
            control(Scene {
                name: "pair",
                friction,
                ..long(size)
            });
        }
    }
    let mut scenes = pairs.clone();
    scenes.extend(long_rows());
    println!("scenes {}", scenes.len());
    let next = AtomicUsize::new(0);
    let shifts = Mutex::new(vec![Vec::new(); scenes.len()]);
    std::thread::scope(|t| {
        for _ in 0..4 {
            t.spawn(|| loop {
                let k = next.fetch_add(1, Ordering::Relaxed);
                let Some(scene) = scenes.get(k) else { break };
                let of_scene = run(scene);
                shifts.lock().expect("no panic")[k] = of_scene;
            });
        }
    });
    let shifts = shifts.into_inner().expect("no panic");
    for (k, rows) in shifts[..pairs.len()].chunks(3).enumerate() {
        let scene = pairs[3 * k];
        let [never, once, six] = rows else {
            unreachable!("three rows per way")
        };
        assert_eq!(
            never[..SETTLED],
            once[..SETTLED],
            "the same run up to the reset"
        );
        assert_eq!(
            never[..SETTLED],
            six[..SETTLED],
            "the same run up to the reset"
        );
        let largest = |v: &[f64]| v.iter().copied().fold(0.0, f64::max);
        println!(
            "PAIR n {} mu {:.1} decides {} spread {} K6 {:.4} six {:.4} never {:.4} | decide nothing: K1 {:.4} \
             largest_six {:.4} largest_never {:.4}",
            scene.cells.iter().product::<i64>(),
            scene.friction as f64 / 10.0,
            u8::from(scene.friction == 0),
            u8::from(scene.spread),
            median(&six[SETTLED..]) - median(&never[SETTLED..]),
            median(&six[SETTLED..]),
            median(&never[SETTLED..]),
            once[SETTLED] - never[SETTLED],
            largest(&six[SETTLED..]),
            largest(&never[SETTLED..])
        );
    }
}
