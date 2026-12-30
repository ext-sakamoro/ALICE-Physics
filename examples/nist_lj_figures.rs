//! The Lennard-Jones law against figures somebody else published.
//!
//! NIST publishes four configurations of atoms with their energy and virial, one column for the
//! shifted force at a cutoff of 3: *Lennard-Jones Fluid Reference Calculations: Cuboid Cell*,
//! NIST Standard Reference Simulation Website, SRD 173. The configurations are not in this
//! repository; `scripts/nist_lj_figures.py` fetches them, checks their sum and calls this.
//!
//! A figure agrees within half a unit of the last digit that is printed. The same comparison
//! with `sigma` off by 1 in 1000 has to miss every figure, or it would not see an error.
//!
//! ```text
//! cargo run --release --example nist_lj_figures -- <directory with the four files>
//! ```
//!
//! Without a directory it compares nothing, says so and ends well. With one, a missing file or
//! fewer than eight figures is an error.

use std::path::Path;

use alice_physics_core::molecular_dynamics::{PeriodicBox, VelocityVerlet};
use alice_physics_core::pair_potential::{LennardJones, PairPotential, ShiftMode, Truncated};
use alice_physics_core::{Fix128, Vec3Fix};

type Failure = Box<dyn std::error::Error>;

/// File number, atoms, and energy and virial, each with half a unit of its last digit.
type Published = (u32, usize, [(f64, f64); 2]);

const PUBLISHED: [Published; 4] = [
    (1, 800, [(-3870.9, 0.05), (317.54, 0.005)]),
    (2, 200, [(-620.12, 0.005), (-445.33, 0.005)]),
    (3, 400, [(-1021.0, 0.05), (-935.78, 0.005)]),
    (4, 30, [(-15.001, 0.0005), (-43.096, 0.0005)]),
];

/// The box and the places: three sides, the number of atoms, then a number and a place each.
fn read(path: &Path, atoms: usize) -> Result<(Vec3Fix, Vec<Vec3Fix>), Failure> {
    let text = std::fs::read_to_string(path)?;
    let mut words = text.split_whitespace();
    let mut numbers = |n: usize| -> Result<Vec<f64>, Failure> {
        let mut found = Vec::with_capacity(n);
        for _ in 0..n {
            let x: f64 = words.next().ok_or("the file ends too early")?.parse()?;
            if !x.is_finite() {
                return Err("a number that is not finite".into());
            }
            found.push(x);
        }
        Ok(found)
    };
    let place = |x: &[f64]| {
        let [x, y, z] = [x[0], x[1], x[2]].map(Fix128::from_f64);
        Vec3Fix::new(x, y, z)
    };
    let sides = place(&numbers(3)?);
    if numbers(1)? != [atoms as f64] {
        return Err(format!("not {atoms} atoms").into());
    }
    let mut places = Vec::with_capacity(atoms);
    for k in 1..=atoms {
        let line = numbers(4)?;
        if line[0] != k as f64 {
            return Err(format!("atom {k} is not in its line").into());
        }
        places.push(place(&line[1..]));
    }
    if words.next().is_some() {
        return Err("more in the file than its atoms".into());
    }
    Ok((sides, places))
}

/// Energy from the integrator, virial `sum of r F(r)` from the force of the same pair law.
fn figures(sides: Vec3Fix, places: &[Vec3Fix], sigma: Fix128) -> Result<[f64; 2], Failure> {
    let law = LennardJones::new(Fix128::ONE, sigma)?;
    let law = Truncated::new(law, Fix128::from_int(3), ShiftMode::ForceShift)?;
    let n = places.len();
    let system = VelocityVerlet::new(
        law,
        PeriodicBox::new(sides)?,
        places.to_vec(),
        vec![Vec3Fix::ZERO; n],
        vec![Fix128::ONE; n],
    )?;
    let (x, bounds) = (system.positions(), system.periodic_box());
    let mut virial = Fix128::ZERO;
    for i in 0..n {
        for j in 0..i {
            let r = bounds.minimum_image(x[i] - x[j]).length();
            virial = virial + r * system.potential().force(r)?;
        }
    }
    Ok([system.potential_energy().to_f64(), virial.to_f64()])
}

fn main() -> Result<(), Failure> {
    let Some(directory) = std::env::args_os().nth(1) else {
        println!(
            "NOT COMPARED: no directory with the four files was given, so 0 figures were compared"
        );
        println!("python3 scripts/nist_lj_figures.py fetches the files and compares all eight");
        return Ok(());
    };
    let off = Fix128::from_ratio(1001, 1000);
    let (mut compared, mut agree, mut seen) = (0, 0, 0);
    for (file, atoms, published) in PUBLISHED {
        let name = format!("lj_sample_config_periodic{file}.txt");
        let (sides, places) =
            read(&Path::new(&directory).join(&name), atoms).map_err(|e| format!("{name}: {e}"))?;
        let ours = figures(sides, &places, Fix128::ONE)?;
        let wrong = figures(sides, &places, off)?;
        for (k, what) in ["energy", "virial"].into_iter().enumerate() {
            let (figure, half) = published[k];
            let (good, caught) = (
                (ours[k] - figure).abs() <= half,
                (wrong[k] - figure).abs() > half,
            );
            println!(
                "{name}|{what}|published={figure}|here={:.6}|allowed={half}|agrees={good}|sigma_off={:.6}|missed={caught}",
                ours[k], wrong[k]
            );
            compared += 1;
            agree += usize::from(good);
            seen += usize::from(caught);
        }
    }
    println!("compared {compared} figures, {agree} agree, {seen} missed with sigma off by 1/1000");
    if [compared, agree, seen] == [8; 3] {
        Ok(())
    } else {
        Err("the law does not give the published figures".into())
    }
}
