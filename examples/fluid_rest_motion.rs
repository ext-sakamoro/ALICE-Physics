//! How far fluid particles move once a body has settled: per window of 0.5 s the largest
//! distance moved per step over `dt`, the largest distance from the start of the window and the
//! largest reported speed at the end. The last windows start with every velocity at 0.
//!
//! `SUMS` rows, per unit of mass: the horizontal speed of the centre, the angular momentum about
//! the vertical axis through the centre and the kinetic energy at the end of the window, then
//! what the pull and what the step added to the first two (vector sums over the window). On a
//! level floor without friction neither may add anything.
//!
//! At one substep the spin added by the step is split further. With `d` the shift of a particle
//! that the step adds to its motion `v dt`, `v` after the pull: `turned` is the sum of
//! `-(v dt + d) x d / dt`, what a push that is central where it is applied (the end of the
//! step) adds because the velocity belongs to the way there; `pairs` is the sum of
//! `x_new x d / dt`, 0 when the pushes are central; the rest is viscosity and confinement. A
//! push that holds a body turning at `w` against a pull `k` has `d = k dt^2 r`, so `turned`
//! alone lets `w` grow at the rate `k dt` per second.
//!
//! `PART` rows split the particles by where they are at the start of the window: `floor`
//! (centre lower than one spacing), else `surface` (the mean of the neighbours within the
//! kernel radius lies more than 3/8 of a spacing away; 3/4 at a flat surface, 0 inside), else
//! `inside`. `BODY` rows hold the shift of the mean position, the turn about the vertical axis
//! through it (the least-squares angle) and what is left of the shifts without the two.
//!
//! Author: Moroya Sakamoto

use alice_physics_core::fluid::{Fluid, FluidConfig};
use alice_physics_core::math::{Fix128, QuatFix, Vec3Fix};
use alice_physics_core::sdf_collider::{ClosureSdf, SdfCollider};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

#[derive(Clone, Copy)]
struct Scene {
    name: &'static str,
    /// lattice cells, x y z
    cells: [i64; 3],
    /// spacing in units of 0.1 mm
    spacing: i64,
    walls: bool,
    /// gravity and the level floor
    ground: bool,
    /// vorticity confinement at its default strength, else none
    confined: bool,
    /// cohesion in units of 0.01 m/s^2
    kappa: i64,
    /// viscosity in tenths
    viscosity: i64,
    /// acceleration to the centroid per metre (1/s^2); 55 % of it in the vertical
    pull: i64,
    /// steps per second
    rate: i64,
    substeps: usize,
    iterations: usize,
    /// windows left alone, and windows that start from rest after them
    windows: [usize; 2],
}

fn length(v: Vec3Fix) -> f64 {
    let (x, y, z) = (v.x.to_f64(), v.y.to_f64(), v.z.to_f64());
    (x * x + y * y + z * z).sqrt()
}

/// per unit of mass: horizontal velocity of the centre (x, z), angular momentum about the
/// vertical axis through the centre, kinetic energy
fn sums(fluid: &Fluid) -> [f64; 4] {
    let n = fluid.positions.len() as f64;
    let (mut c, mut m) = ([0.0; 2], [0.0; 2]);
    for (p, v) in fluid.positions.iter().zip(&fluid.velocities) {
        c[0] += p.x.to_f64() / n;
        c[1] += p.z.to_f64() / n;
        m[0] += v.x.to_f64() / n;
        m[1] += v.z.to_f64() / n;
    }
    let (mut spin, mut energy) = (0.0, 0.0);
    for (p, v) in fluid.positions.iter().zip(&fluid.velocities) {
        let (x, z) = (p.x.to_f64() - c[0], p.z.to_f64() - c[1]);
        spin += (z * (v.x.to_f64() - m[0]) - x * (v.z.to_f64() - m[1])) / n;
        energy += length(*v).powi(2) / (2.0 * n);
    }
    [m[0], m[1], spin, energy]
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

/// shift of the mean (m), turn about the vertical through it (rad), and the largest and the
/// root mean square shift that is left without the two (m)
fn rigid(from: &[Vec3Fix], to: &[Vec3Fix]) -> [f64; 4] {
    let n = from.len() as f64;
    let flat = |v: &[Vec3Fix]| -> Vec<[f64; 3]> {
        let p: Vec<[f64; 3]> = v
            .iter()
            .map(|p| [p.x.to_f64(), p.y.to_f64(), p.z.to_f64()])
            .collect();
        p
    };
    let mean = |v: &[[f64; 3]]| {
        let mut m = [0.0; 3];
        for p in v {
            for (m, p) in m.iter_mut().zip(p) {
                *m += p / n;
            }
        }
        m
    };
    let (a, b) = (flat(from), flat(to));
    let (ma, mb) = (mean(&a), mean(&b));
    let (mut cross, mut dot) = (0.0, 0.0);
    for (p, q) in a.iter().zip(&b) {
        let (px, pz, qx, qz) = (p[0] - ma[0], p[2] - ma[2], q[0] - mb[0], q[2] - mb[2]);
        cross += px * qz - pz * qx;
        dot += px * qx + pz * qz;
    }
    let turn = cross.atan2(dot);
    let (sin, cos) = turn.sin_cos();
    let (mut most, mut squares) = (0.0_f64, 0.0);
    for (p, q) in a.iter().zip(&b) {
        let (px, pz) = (p[0] - ma[0], p[2] - ma[2]);
        let left = [
            q[0] - mb[0] - (cos * px - sin * pz),
            (q[1] - mb[1]) - (p[1] - ma[1]),
            q[2] - mb[2] - (sin * px + cos * pz),
        ];
        let d2 = left[0] * left[0] + left[1] * left[1] + left[2] * left[2];
        most = most.max(d2.sqrt());
        squares += d2;
    }
    let shift = [mb[0] - ma[0], mb[1] - ma[1], mb[2] - ma[2]];
    let shift = (shift[0] * shift[0] + shift[1] * shift[1] + shift[2] * shift[2]).sqrt();
    [shift, turn, most, (squares / n).sqrt()]
}

fn run(scene: Scene) {
    let s = Fix128::from_ratio(scene.spacing, 10_000);
    let n = |k: i64| Fix128::from_int(k) * s;
    let h = n(2);
    let rho = Fix128::from_int(1000);
    let config = FluidConfig {
        kernel_radius: h,
        rest_spacing: s,
        particle_mass: FluidConfig::lattice_mass(rho, h, s),
        substeps: scene.substeps,
        iterations: scene.iterations,
        viscosity: Fix128::from_ratio(scene.viscosity, 10),
        gravity: if scene.ground {
            Vec3Fix::new(Fix128::ZERO, Fix128::from_ratio(-76, 10), Fix128::ZERO)
        } else {
            Vec3Fix::ZERO
        },
        surface_tension: Fix128::from_ratio(scene.kappa, 100),
        ..FluidConfig::default()
    };
    let config = if scene.confined {
        config
    } else {
        FluidConfig {
            vorticity_strength: Fix128::ZERO,
            ..config
        }
    };
    let half = s.half();
    let [a, b, c] = scene.cells;
    let block = Fluid::new_block(
        Vec3Fix::new(half, half, half),
        // a quarter of a spacing beyond the last row, so that no row is lost to rounding
        Vec3Fix::new(n(a) - half.half(), n(b) - half.half(), n(c) - half.half()),
        s,
        config,
    );
    let floor = SdfCollider::new_static(
        Box::new(ClosureSdf::new(|_, y, _| y, |_, _, _| (0.0, 1.0, 0.0))),
        Vec3Fix::ZERO,
        QuatFix::IDENTITY,
    )
    .expect("a field without walls");
    let far = n(24);
    let mut fluid = block;
    if scene.ground {
        fluid = fluid
            .with_sdf_body(
                floor,
                Vec3Fix::new(-far, -n(3), -far),
                Vec3Fix::new(far + n(a), n(4), far + n(c)),
            )
            .expect("the field has no walls");
    }
    if scene.walls {
        fluid = fluid
            .with_tank(Vec3Fix::ZERO, Vec3Fix::new(n(a), n(4 * b), n(c)))
            .expect("the tank has a volume");
    }
    let dt = Fix128::from_ratio(1, scene.rate);
    let count = fluid.particle_count();
    assert_eq!(count as i64, a * b * c, "the whole lattice is laid");
    let clock = Instant::now();
    let [free, from_rest] = scene.windows;
    for window in 0..free + from_rest {
        if window >= free {
            fluid.velocities.fill(Vec3Fix::ZERO);
        }
        let start = fluid.positions.clone();
        let part = parts(&start, s.to_f64());
        let mut added = [[0.0_f64; 3]; 2];
        let mut split = [0.0_f64; 2];
        let mut by_part = [[0.0_f64; 2]; 3];
        let (mut fastest, mut furthest) = (0.0_f64, 0.0_f64);
        for _ in 0..scene.rate / 2 {
            let at_start = sums(&fluid);
            if scene.pull != 0 {
                let mut sum = Vec3Fix::ZERO;
                for p in &fluid.positions {
                    sum = sum + *p;
                }
                let mean = sum * (Fix128::ONE / Fix128::from_int(count as i64));
                let gain = Fix128::from_int(scene.pull) * dt;
                let upright = gain * Fix128::from_ratio(55, 100);
                for (v, p) in fluid.velocities.iter_mut().zip(&fluid.positions) {
                    v.x = v.x + (mean.x - p.x) * gain;
                    v.y = v.y + (mean.y - p.y) * upright;
                    v.z = v.z + (mean.z - p.z) * gain;
                }
            }
            let before = fluid.positions.clone();
            let pulled = sums(&fluid);
            let free_way: Vec<Vec3Fix> = fluid.velocities.iter().map(|v| *v * dt).collect();
            fluid.step(dt).expect("the solid has no walls");
            let stepped = sums(&fluid);
            if scene.substeps == 1 {
                let share = scene.rate as f64 / count as f64;
                for ((new, old), free) in fluid.positions.iter().zip(&before).zip(&free_way) {
                    let way = *new - *old;
                    let d = way - *free;
                    split[0] -= way.cross(d).y.to_f64() * share;
                    split[1] += (*new).cross(d).y.to_f64() * share;
                }
            }
            for k in 0..3 {
                added[0][k] += pulled[k] - at_start[k];
                added[1][k] += stepped[k] - pulled[k];
            }
            for (((p, q), o), k) in fluid.positions.iter().zip(&before).zip(&start).zip(&part) {
                let (speed, shift) = (length(*p - *q) * scene.rate as f64, length(*p - *o));
                by_part[*k][0] = by_part[*k][0].max(speed);
                by_part[*k][1] = by_part[*k][1].max(shift);
                fastest = fastest.max(speed);
                furthest = furthest.max(shift);
            }
        }
        let largest =
            |f: &dyn Fn(&Vec3Fix) -> f64, v: &[Vec3Fix]| v.iter().map(f).fold(0.0, f64::max);
        println!(
            "ROW {} n {count} kappa {} visc {} rate {} sub {} it {} t {} {} u {fastest:.5} \
             drift_mm {:.4} vel {:.5} top {:.4} spent {:.0}",
            scene.name,
            scene.kappa as f64 / 100.0,
            scene.viscosity as f64 / 10.0,
            scene.rate,
            scene.substeps,
            scene.iterations,
            (window + 1) as f64 * 0.5,
            if window >= free { "rest" } else { "free" },
            furthest * 1000.0,
            largest(&|v| length(*v), &fluid.velocities),
            largest(&|p| p.y.to_f64(), &fluid.positions),
            clock.elapsed().as_secs_f64()
        );
        let label = format!(
            "{} n {count} visc {} sub {} it {} t {} {}",
            scene.name,
            scene.viscosity as f64 / 10.0,
            scene.substeps,
            scene.iterations,
            (window + 1) as f64 * 0.5,
            if window >= free { "rest" } else { "free" }
        );
        let [x, z, spin, energy] = sums(&fluid);
        let across = |a: [f64; 3]| (a[0] * a[0] + a[1] * a[1]).sqrt();
        println!(
            "SUMS {label} centre {:.3e} spin {spin:.3e} energy {energy:.3e} pull_centre {:.3e} \
             pull_spin {:.3e} step_centre {:.3e} step_spin {:.3e} turned {:.3e} pairs {:.3e}",
            (x * x + z * z).sqrt(),
            across(added[0]),
            added[0][2],
            across(added[1]),
            added[1][2],
            split[0],
            split[1]
        );
        for (k, name) in PARTS.iter().enumerate() {
            let (mut members, mut squares) = (0_usize, 0.0);
            for ((p, o), _) in fluid
                .positions
                .iter()
                .zip(&start)
                .zip(&part)
                .filter(|(_, i)| **i == k)
            {
                members += 1;
                squares += length(*p - *o).powi(2);
            }
            println!(
                "PART {label} {name} members {members} u {:.5} drift_mm {:.4} rms_mm {:.4}",
                by_part[k][0],
                by_part[k][1] * 1000.0,
                (squares / members.max(1) as f64).sqrt() * 1000.0
            );
        }
        let [shift, turn, most, rms] = rigid(&start, &fluid.positions);
        let extent = |axis: &dyn Fn(&Vec3Fix) -> Fix128| {
            let along = fluid.positions.iter().map(|p| axis(p).to_f64());
            along.clone().fold(f64::MIN, f64::max) - along.fold(f64::MAX, f64::min)
        };
        println!(
            "BODY {label} shift_mm {:.4} turn_rad {turn:.6} left_max_mm {:.4} left_rms_mm {:.4} \
             wide_x {:.4} high {:.4} wide_z {:.4}",
            shift * 1000.0,
            most * 1000.0,
            rms * 1000.0,
            extent(&|p| p.x),
            extent(&|p| p.y),
            extent(&|p| p.z)
        );
    }
}

fn scenes() -> Vec<Scene> {
    let pulled = |cells, spacing, iterations, substeps| Scene {
        name: "pull",
        cells,
        spacing,
        walls: false,
        ground: true,
        confined: true,
        kappa: 0,
        viscosity: 3,
        pull: 58,
        rate: 60,
        substeps,
        iterations,
        windows: [34, 6],
    };
    let sizes = [([14, 7, 11], 325), ([10, 5, 10], 420), ([10, 5, 5], 530)];
    let mut out = Vec::new();
    // does the creep at two substeps go away as the solver converges
    for (cells, spacing) in [sizes[1], sizes[2]] {
        for iterations in [20, 40] {
            out.push(pulled(cells, spacing, iterations, 2));
        }
    }
    // 60 s: at the limit of the growing turn, and above it
    let long = |base: Scene, viscosity| Scene {
        name: "long",
        viscosity,
        windows: [120, 0],
        ..base
    };
    out.push(long(pulled(sizes[0].0, sizes[0].1, 4, 2), 3));
    out.push(long(pulled(sizes[0].0, sizes[0].1, 4, 1), 10));
    out.push(long(pulled(sizes[2].0, sizes[2].1, 4, 1), 10));
    // the free body whose turn did not grow, now with its shape
    for (cells, spacing) in [sizes[0], sizes[2]] {
        out.push(Scene {
            name: "afloat",
            ground: false,
            ..pulled(cells, spacing, 2, 1)
        });
    }
    out
}

fn main() {
    let scenes = scenes();
    println!("scenes {}", scenes.len());
    let next = AtomicUsize::new(0);
    std::thread::scope(|t| {
        for _ in 0..4 {
            t.spawn(|| {
                while let Some(scene) = scenes.get(next.fetch_add(1, Ordering::Relaxed)) {
                    run(*scene);
                }
            });
        }
    });
}
