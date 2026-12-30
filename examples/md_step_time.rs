//! What a step of [`VelocityVerlet`] costs, by the number of atoms, the density and the shape of
//! the box: Lennard-Jones, shifted force, cutoff 1.8, atoms on a lattice with small speeds.
//!
//! One line a scene: median and 95th percentile of a step in microseconds, and at the end the
//! pairs inside the cutoff, the pairs looked at and the cells. The crystals (four atoms a cube,
//! nearest distance 1) fit in three cells or fewer along each side, so every pair is looked at.
//!
//! ```text
//! cargo run --release --example md_step_time
//! ```

use std::time::Instant;

use alice_physics_core::math::{Fix128, Vec3Fix};
use alice_physics_core::molecular_dynamics::{PeriodicBox, VelocityVerlet};
use alice_physics_core::pair_potential::{LennardJones, ShiftMode, Truncated};

const STEPS: usize = 200;

/// Four atoms a cube, the closest packing.
const CRYSTAL: [[i64; 3]; 4] = [[0, 0, 0], [1, 1, 0], [1, 0, 1], [0, 1, 1]];

fn now() -> Instant {
    #[expect(
        clippy::disallowed_methods,
        reason = "timing harness: this program measures wall time; nothing it steps reads the clock"
    )]
    let t = Instant::now();
    t
}

/// Cells along a side, as the law cuts it: no cell narrower than the cutoff.
fn cells(side: f64) -> usize {
    ((side / (1.8 * (1.0 + 1.0 / 1_048_576.0))) as usize).max(1)
}

/// Pairs of atoms in the same cell or in cells next to each other, through the edge too.
fn looked_at(x: &[Vec3Fix], sides: Vec3Fix) -> usize {
    let l = [sides.x.to_f64(), sides.y.to_f64(), sides.z.to_f64()];
    let place = |p: &Vec3Fix| {
        let p = [p.x.to_f64(), p.y.to_f64(), p.z.to_f64()];
        [0, 1, 2].map(|k| {
            let n = cells(l[k]);
            ((p[k] / l[k] * n as f64) as usize).min(n - 1)
        })
    };
    let at: Vec<[usize; 3]> = x.iter().map(place).collect();
    let near = |a: usize, b: usize, n: usize| {
        let d = a.abs_diff(b);
        d <= 1 || d + 1 >= n
    };
    (0..at.len())
        .flat_map(|i| (0..i).map(move |j| (i, j)))
        .filter(|&(i, j)| (0..3).all(|k| near(at[i][k], at[j][k], cells(l[k]))))
        .count()
}

fn main() {
    let one = Fix128::ONE;
    let cutoff = Fix128::from_ratio(9, 5);
    // (name, places along x, y, z, their distance in ten thousandths)
    let scenes: [(&str, [i64; 3], i64); 10] = [
        ("dense", [4, 4, 2], 10_500),
        ("dense", [8, 4, 4], 10_500),
        ("dense", [8, 8, 8], 10_500),
        ("thin", [4, 4, 2], 27_000),
        ("thin", [8, 4, 4], 27_000),
        ("thin", [8, 8, 8], 27_000),
        ("flat", [16, 8, 1], 11_200),
        ("flat", [32, 16, 1], 11_200),
        ("crystal", [3, 3, 3], 14_143),
        ("crystal", [5, 5, 5], 14_143),
    ];
    for (name, count, spacing) in scenes {
        let a = Fix128::from_ratio(spacing, 10_000);
        let side = |n: i64| {
            let l = a * Fix128::from_int(n);
            if l < cutoff.double() {
                Fix128::from_int(4)
            } else {
                l
            }
        };
        let sides = Vec3Fix::new(side(count[0]), side(count[1]), side(count[2]));
        let in_a_cube = if name == "crystal" {
            &CRYSTAL[..]
        } else {
            &CRYSTAL[..1]
        };
        let (mut places, mut speeds) = (Vec::new(), Vec::new());
        for z in 0..count[2] {
            for y in 0..count[1] {
                for x in 0..count[0] {
                    for (k, o) in in_a_cube.iter().enumerate() {
                        let at =
                            |c: i64, half: i64| a * Fix128::from_ratio(4 * c + 2 * half + 1, 4);
                        places.push(Vec3Fix::new(at(x, o[0]), at(y, o[1]), at(z, o[2])));
                        let s = |m: i64| Fix128::from_ratio((m * 7919) % 13 - 6, 6);
                        let (x, y, z) = (x + 3 * k as i64, y, z);
                        let up = if count[2] == 1 {
                            Fix128::ZERO
                        } else {
                            s(x + 5 * y + 11 * z)
                        };
                        speeds.push(Vec3Fix::new(s(3 * x + y + 2 * z), s(x + 7 * y + z), up));
                    }
                }
            }
        }
        let n = places.len();
        let lj = LennardJones::new(one, one).expect("unit atoms");
        let cut = Truncated::new(lj, cutoff, ShiftMode::ForceShift).expect("a cutoff");
        let bounds = PeriodicBox::new(sides).expect("a box");
        let mut md =
            VelocityVerlet::new(cut, bounds, places, speeds, vec![one; n]).expect("a system");
        let h = Fix128::from_ratio(1, 128);
        let mut times: Vec<f64> = (0..STEPS)
            .map(|_| {
                let start = now();
                md.try_step(h).expect("a calm system");
                (now() - start).as_secs_f64() * 1e6
            })
            .collect();
        times.sort_by(f64::total_cmp);
        let x = md.positions();
        let pairs = (0..n)
            .flat_map(|i| (0..i).map(move |j| (i, j)))
            .filter(|&(i, j)| bounds.minimum_image(x[i] - x[j]).length() < cutoff)
            .count();
        let energy = md.total_energy().to_f64() / n as f64;
        println!(
            "MD|{name}|atoms={n}|pairs={pairs}|looked_at={}|cells={}|median={:.1}|p95={:.1}|energy_an_atom={energy:.4}",
            looked_at(x, sides),
            [sides.x, sides.y, sides.z].map(|l| cells(l.to_f64())).iter().product::<usize>(),
            times[STEPS / 2],
            times[STEPS * 95 / 100],
        );
    }
}
