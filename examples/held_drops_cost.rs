//! Temporary, on this branch only: the time and the field reads of a step with 100 hanging drops.

use alice_physics_core::hanging_drop::{HoldRule, Holding};
use alice_physics_core::math::{Fix128, Vec3Fix};
use alice_physics_core::particle::{HeldTarget, LandingTarget, Particle, ParticleSystem, RunOff};
use alice_physics_core::rng::DeterministicRng;
use alice_physics_core::sdf_collider::ClosureSdf;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::Arc;
use std::time::SystemTime;

const STEPS: usize = 400;

fn v(x: f64, y: f64, z: f64) -> Vec3Fix {
    Vec3Fix::new(
        Fix128::from_f64(x),
        Fix128::from_f64(y),
        Fix128::from_f64(z),
    )
}

fn run(name: &str, holding: Holding, drops: usize, rain: usize, moves: bool) {
    let reads = Arc::new(AtomicU64::new(0));
    let (a, b) = (reads.clone(), reads.clone());
    let r = 0.005_f32;
    // a level round bar along z, its lowest line at y = 0
    let field = ClosureSdf::new(
        move |x, y, _| {
            a.fetch_add(1, Relaxed);
            x.hypot(y - r) - r
        },
        move |x, y, _| {
            b.fetch_add(1, Relaxed);
            let d = x.hypot(y - r).max(1e-9);
            (x / d, (y - r) / d, 0.0)
        },
    );
    let water = Fix128::from_f64;
    let rule = HoldRule::new(
        water(0.0728),
        water(998.0),
        water(0.5),
        water(0.1),
        water(0.0181),
        200,
    )
    .expect("water");
    let mut system = ParticleSystem::new(4000, v(0.0, -9.81, 0.0));
    let mass = Fix128::from_f64(1e-7);
    let life = Fix128::from_int(1000);
    let put = |s: &mut ParticleSystem, x: f64, y: f64, z: f64| {
        let p = Particle::new(v(x, y, z), v(0.05, 0.0, 0.0), life, mass);
        s.particles.push(p);
    };
    for i in 0..drops {
        put(&mut system, 0.0, 0.0101, 0.02 * i as f64);
    }
    let still = |p: Vec3Fix| alice_physics_core::hanging_drop::Carried::To(p);
    let held = [HeldTarget {
        holding,
        motion: moves.then_some(&still as &dyn Fn(Vec3Fix) -> _),
    }];
    let targets = [LandingTarget::Field(&field)];
    let mut rng = DeterministicRng::new(1);
    let run_off = RunOff {
        drag: Fix128::from_int(20),
        drip_cos: Fix128::from_f64(0.9),
    };
    let dt = Fix128::from_ratio(1, 60);
    let step = |s: &mut ParticleSystem, rng: &mut DeterministicRng| {
        s.step_with_held_drops(dt, rng, &targets, &held, water(0.01), run_off, &rule)
            .expect("a step")
    };
    for _ in 0..240 {
        step(&mut system, &mut rng);
    }
    let hanging = |s: &ParticleSystem| {
        (0..s.particles.len())
            .filter(|&i| s.held_drop(i).is_some())
            .count()
    };
    let before = hanging(&system);
    reads.store(0, Relaxed);
    let mut times = Vec::new();
    for k in 0..STEPS {
        for j in 0..rain {
            let z = 0.02 * ((k * rain + j) % drops.max(1)) as f64;
            put(&mut system, 0.0045, 0.012, z + 0.004);
        }
        let t = SystemTime::now();
        step(&mut system, &mut rng);
        times.push(t.elapsed().map_or(f64::NAN, |d| d.as_secs_f64() * 1e3));
        // the dead slots are not reused by hand-placed parcels
        while system.particles.last().is_some_and(|p| !p.alive) {
            system.particles.pop();
        }
    }
    times.sort_by(f64::total_cmp);
    println!(
        "COST {name} hanging {before} to {} slots {} reads per step {} ms median {:.3} p95 {:.3}",
        hanging(&system),
        system.particles.len(),
        reads.load(Relaxed) / STEPS as u64,
        times[STEPS / 2],
        times[STEPS * 95 / 100],
    );
}

fn main() {
    run("no_drops", Holding::Field, 0, 0, false);
    run("field_still", Holding::Field, 100, 0, false);
    run("field_moving", Holding::Field, 100, 0, true);
    run("field_rain5", Holding::Field, 100, 5, false);
    run("drips_rain5", Holding::Drips, 100, 5, false);
}
