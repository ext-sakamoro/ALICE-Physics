//! What a step of [`AtomBoxParticipant`] costs in a world, by the number of atoms, the density,
//! the shape of the box and its cells: atoms on a lattice with small speeds, one step of the
//! atoms in each world step. The scenes with few atoms run a second time with 50 in each world
//! step, so that the world's own part is spread over them.
//!
//! One line a scene: median and 95th percentile of a step of the atoms in microseconds, and at
//! the end the pairs inside the cutoff, the pairs looked at and the cells. The crystals (four
//! atoms a cube, nearest distance 1) fit in three cells or fewer along each side, so every pair
//! is looked at.
//!
//! ```text
//! cargo run --release --example atom_box_step_time
//! ```

use std::time::Instant;

use alice_physics_core::atom_box::{AtomBoxConfig, AtomBoxParticipant};
use alice_physics_core::{Fix128, PhysicsConfig, PhysicsWorld, Vec3Fix};

/// World steps timed in each scene.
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

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let one = Fix128::ONE;
    let cutoff = Fix128::from_ratio(9, 5);
    // name, places along x, y, z, their distance in ten thousandths, the sides of a box larger
    // than the lattice in tenths (0: as large as the lattice), steps in each world step
    let scenes: [(&str, [i64; 3], i64, i64, i64); 20] = [
        ("dense", [4, 4, 2], 10_500, 0, 1),
        ("dense", [8, 4, 4], 10_500, 0, 1),
        ("dense", [8, 8, 4], 10_500, 0, 1),
        ("thin", [4, 4, 2], 27_000, 0, 1),
        ("thin", [8, 4, 4], 27_000, 0, 1),
        ("thin", [8, 8, 4], 27_000, 0, 1),
        ("flat", [16, 8, 1], 11_200, 0, 1),
        ("flat", [16, 16, 1], 11_200, 0, 1),
        ("crystal", [3, 3, 3], 14_143, 0, 1),
        ("crystal", [4, 4, 4], 14_143, 0, 1),
        // 4096 cells, the most a box may have
        ("wide", [2, 1, 1], 10_500, 290, 1),
        ("wide", [2, 1, 1], 10_500, 290, 50),
        ("wide", [4, 4, 2], 10_500, 290, 1),
        ("wide", [4, 4, 2], 10_500, 290, 50),
        ("wide", [8, 8, 4], 10_500, 290, 1),
        // 512 cells, then 8
        ("wide", [2, 1, 1], 10_500, 145, 1),
        ("wide", [2, 1, 1], 10_500, 145, 50),
        ("wide", [8, 8, 4], 10_500, 145, 1),
        ("wide", [2, 1, 1], 10_500, 40, 1),
        ("wide", [2, 1, 1], 10_500, 40, 50),
    ];
    for (name, count, spacing, wide, each) in scenes {
        let a = Fix128::from_ratio(spacing, 10_000);
        let side = |n: i64| {
            let l = if wide > 0 {
                Fix128::from_ratio(wide, 10)
            } else {
                a * Fix128::from_int(n)
            };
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
        let atoms = AtomBoxParticipant::new(&AtomBoxConfig {
            diameter: one,
            speed: one,
            sides,
            places,
            velocities: speeds,
        })?;
        let h = atoms.step_length() * Fix128::from_int(each);
        let mut world = PhysicsWorld::new(PhysicsConfig::default());
        let index = world
            .add_participant_typed(atoms)
            .map_err(|e| format!("register: {e:?}"))?;
        let mut times = Vec::with_capacity(STEPS);
        for _ in 0..STEPS {
            let start = now();
            world.step(h).map_err(|e| format!("step: {e:?}"))?;
            times.push((now() - start).as_secs_f64() * 1e6 / each as f64);
        }
        times.sort_by(f64::total_cmp);
        let (pairs, seen, energy, steps) = world
            .with_participant_mut::<AtomBoxParticipant, _>(index, |a| {
                let (x, bounds) = (a.system().positions(), a.system().periodic_box());
                let pairs = (0..n)
                    .flat_map(|i| (0..i).map(move |j| (i, j)))
                    .filter(|&(i, j)| bounds.minimum_image(x[i] - x[j]).length() < cutoff)
                    .count();
                let energy = a.kinetic_energy() + a.potential_energy();
                (
                    pairs,
                    looked_at(x, sides),
                    energy.to_f64() / n as f64,
                    a.steps(),
                )
            })
            .map_err(|e| format!("{e:?}"))?;
        if steps != STEPS as u64 * each as u64 {
            return Err(format!("{name} with {n} atoms took {steps} steps").into());
        }
        println!(
            "ATOM|{name}|each={each}|atoms={n}|pairs={pairs}|looked_at={seen}|cells={}|median={:.2}|p95={:.2}|energy_an_atom={energy:.4}",
            [sides.x, sides.y, sides.z].map(|l| cells(l.to_f64())).iter().product::<usize>(),
            times[STEPS / 2],
            times[STEPS * 95 / 100],
        );
    }
    Ok(())
}
