//! The fluid in doubles (`FluidF64`): a small block taken over from the law in fixed point.
//!
//! A block of 4 x 5 x 4 particles falls onto a level floor. After half a second of the law in
//! fixed point the state is taken over, and both laws go on from it for half a second more. It
//! prints how far apart they end (they do not give the same bits), what the floor gave the body
//! in the last step beside the body's weight over that step, the pairs of the last pass and the
//! largest density. A body made from the places and speeds of the takeover alone goes the same
//! way, to the bit. Then a push upward, a stored state and the same steps again from it: the same
//! bits. Last the names of the runs the law's identifier is folded from.
//!
//! ```bash
//! cargo run --release --example fluid_f64_block --features std
//! ```
//!
//! Author: Moroya Sakamoto

use alice_physics_core::fluid::{Fluid, FluidConfig};
use alice_physics_core::fluid_f64::{FluidF64, FluidF64Refusal, FLUID_F64_PINS};
use alice_physics_core::math::{Fix128, QuatFix, Vec3Fix};
use alice_physics_core::sdf_collider::{ClosureSdf, SdfCollider};

fn main() -> Result<(), FluidF64Refusal> {
    let dt = Fix128::from_ratio(1, 60);
    let config = FluidConfig {
        gravity: Vec3Fix::new(Fix128::ZERO, Fix128::from_ratio(-981, 100), Fix128::ZERO),
        ..FluidF64::config()
    };
    let at = |n: i64| config.rest_spacing * Fix128::from_int(n);
    let mut block = Vec::new();
    for x in 0..4 {
        for y in 2..7 {
            for z in 0..4 {
                block.push(Vec3Fix::new(at(x), at(y), at(z)));
            }
        }
    }
    let floor = || {
        SdfCollider::new_static(
            Box::new(ClosureSdf::new(|_, y, _| y, |_, _, _| (0.0, 1.0, 0.0))),
            Vec3Fix::ZERO,
            QuatFix::IDENTITY,
        )
        .expect("a field without walls")
    };
    let mut fixed = Fluid::new(block, config)
        .with_sdf_body(
            floor(),
            Vec3Fix::new(at(-20), at(-2), at(-20)),
            Vec3Fix::new(at(24), at(2), at(24)),
        )
        .expect("a field without walls");
    for _ in 0..30 {
        fixed.step(dt).expect("a field without walls");
    }

    let mut doubles = FluidF64::taking_over(&fixed, Fix128::ZERO)?;
    // the same body made from its places and speeds alone
    let mut made = FluidF64::new(
        &config,
        &floor(),
        Fix128::ZERO,
        doubles.places(),
        doubles.speeds(),
    )?;
    for _ in 0..30 {
        fixed.step(dt).expect("a field without walls");
        doubles.step(dt)?;
        made.step(dt)?;
    }
    let apart = fixed
        .positions
        .iter()
        .zip(doubles.places())
        .flat_map(|(a, b)| {
            [
                a.x.to_f64() - b[0],
                a.y.to_f64() - b[1],
                a.z.to_f64() - b[2],
            ]
        })
        .fold(0.0, |most: f64, d| most.max(d.abs()));
    println!("half a second after the takeover the two laws are at most {apart:e} m apart");
    let weight = 80.0 * config.particle_mass.to_f64() * 9.81 / 60.0;
    println!(
        "in the last step the floor gave {:.4} N s, the weight is {weight:.4} N s",
        doubles.floor_impulse()[1]
    );
    println!(
        "pairs in the last pass {}, largest density {:.1} kg/m^3",
        doubles.pairs()[3],
        doubles.densities().iter().copied().fold(0.0, f64::max)
    );

    let ends = |body: &FluidF64| -> Vec<u64> {
        let numbers = body.places().iter().chain(body.speeds());
        numbers.flatten().map(|x| x.to_bits()).collect()
    };
    assert_eq!(
        ends(&made),
        ends(&doubles),
        "a body made from places and speeds goes another way"
    );
    println!("a body made from the same places and speeds goes on with the same bits");

    doubles.add_speeds(&[[0.0, 1.0, 0.0]; 80])?;
    let kept = doubles.store();
    for _ in 0..30 {
        doubles.step(dt)?;
    }
    let first = ends(&doubles);
    doubles.load(&kept)?;
    for _ in 0..30 {
        doubles.step(dt)?;
    }
    assert_eq!(first, ends(&doubles), "the stored state goes another way");
    println!(
        "a stored state of {} bytes goes on with the same bits",
        kept.len()
    );
    let names: Vec<&str> = FLUID_F64_PINS.iter().map(|(name, _)| *name).collect();
    println!(
        "the identifier is folded from the ends of: {}",
        names.join("; ")
    );
    Ok(())
}
