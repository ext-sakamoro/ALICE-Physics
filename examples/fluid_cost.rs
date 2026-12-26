//! The recorded steps of a run once more, alone: what each part of a step works and how long it takes.
//!
//! Argument: the recording. Every step begins from the recorded bits and must end in the recorded ones.
use alice_physics_core::fluid::{Fluid, FluidConfig, FrictionCoefficient};
use alice_physics_core::math::{Fix128, QuatFix, Vec3Fix};
use alice_physics_core::sdf_collider::{ClosureSdf, SdfCollider};
use alice_physics_core::tally::{take, PARTS, WORK};
use std::time::Instant;

const N: usize = 250;
const HEAD: usize = 8 + 8 * WORK.len();
const STATE: usize = N * 96;
const ROW: usize = HEAD + STATE + 8;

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
fn hash(fluid: &Fluid) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325_u64;
    for v in fluid.positions.iter().chain(&fluid.velocities) {
        for c in [v.x, v.y, v.z] {
            for b in c.hi.to_le_bytes().into_iter().chain(c.lo.to_le_bytes()) {
                h = (h ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01B3);
            }
        }
    }
    h
}
fn fix(v: [f64; 3]) -> Vec3Fix {
    Vec3Fix::new(
        Fix128::from_f64(v[0]),
        Fix128::from_f64(v[1]),
        Fix128::from_f64(v[2]),
    )
}

fn main() {
    let file = std::env::args().nth(1).expect("the recording");
    let all = std::fs::read(file).expect("read");
    assert!(!all.is_empty() && all.len() % ROW == 0, "whole rows");
    let rows: Vec<&[u8]> = all.chunks_exact(ROW).collect();
    let states: Vec<Vec<Vec3Fix>> = rows
        .iter()
        .map(|r| vectors(&r[HEAD..HEAD + STATE]))
        .collect();
    // the scene of the recording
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
    println!(
        "SCENE rows {} surface_tension {} epsilon {} relaxation {} artificial_pressure {} damping {:?}",
        rows.len(),
        fluid.config.surface_tension.to_f64(),
        fluid.config.epsilon.to_f64(),
        fluid.config.relaxation.to_f64(),
        fluid.config.artificial_pressure.to_f64(),
        fluid.config.damping_rate
    );
    // which steps belong to which group
    let low = |v: &[Vec3Fix]| v[..N].iter().map(|p| p.y.to_f64()).fold(f64::MAX, f64::min);
    let sinks = |v: &[Vec3Fix]| v[N..].iter().map(|p| p.y.to_f64()).sum::<f64>() < 0.0;
    let letter = |k: usize| rows[k][0];
    let settled = rows.iter().filter(|r| r[0] == b's').count();
    assert_eq!(settled, 600, "the settling");
    let mut groups: Vec<(&str, Vec<usize>)> = vec![("rest", (540..600).collect())];
    for (arm, name, air) in [
        (b'p', "landing_hard", "other_hard"),
        (b'5', "landing_soft", "other_soft"),
    ] {
        let of: Vec<usize> = (0..rows.len()).filter(|&k| letter(k) == arm).collect();
        assert!(of.len() > 600, "a whole arm");
        let touches: Vec<usize> = of[1..]
            .iter()
            .copied()
            .filter(|&k| low(&states[k]) < 0.01 && low(&states[k - 1]) >= 0.01 && sinks(&states[k]))
            .collect();
        println!(
            "TOUCHES {name} {} at {:?}",
            touches.len(),
            touches.iter().map(|k| k - of[0]).collect::<Vec<_>>()
        );
        let near = |k: &usize| touches.iter().any(|t| (*t..*t + 20).contains(k));
        groups.push((name, of.iter().copied().filter(near).collect()));
        groups.push((air, of.iter().copied().filter(|k| !near(k)).collect()));
    }
    let mut same = 0usize;
    for (name, steps) in &groups {
        let repeats = if *name == "rest" { 10 } else { 1 };
        let mut spent: Vec<f64> = Vec::new();
        let (mut counts, mut clock) = ([[0u64; WORK.len()]; PARTS.len()], [0u64; PARTS.len()]);
        let mut hand = [0u64; WORK.len()];
        let mut pairs: Vec<u64> = Vec::new();
        for _ in 0..repeats {
            for &k in steps {
                fluid.positions.copy_from_slice(&states[k][..N]);
                fluid.velocities.copy_from_slice(&states[k][N..]);
                take();
                let begin = Instant::now();
                fluid.step(Fix128::from_ratio(1, 60)).expect("no walls");
                spent.push(begin.elapsed().as_nanos() as f64 / 1e6);
                let (c, t) = take();
                assert_eq!(
                    hash(&fluid),
                    word(&rows[k][ROW - 8..]),
                    "step {k}: other bits"
                );
                same += 1;
                for (a, b) in counts.iter_mut().flatten().zip(c.iter().flatten()) {
                    *a += b;
                }
                for (a, b) in clock.iter_mut().zip(t) {
                    *a += b;
                }
                for (a, b) in hand.iter_mut().zip(rows[k][8..HEAD].chunks_exact(8)) {
                    *a += word(b);
                }
                pairs.push(c[3][7]);
            }
        }
        assert!(!spent.is_empty(), "{name}: no step");
        let n = spent.len() as f64;
        spent.sort_by(f64::total_cmp);
        pairs.sort_unstable();
        println!(
            "STEP {name} steps {n} ms median {:.4} p95 {:.4} mean {:.4} pairs_least {} pairs_most {}",
            spent[spent.len() / 2],
            spent[spent.len() * 95 / 100],
            spent.iter().sum::<f64>() / n,
            pairs[0],
            pairs[pairs.len() - 1]
        );
        counts[12] = hand;
        for (p, part) in PARTS.iter().enumerate() {
            print!("PART {name} {part} ms {:.4}", clock[p] as f64 / n / 1e6);
            for (w, work) in WORK.iter().enumerate() {
                print!(" {work} {:.1}", counts[p][w] as f64 / n);
            }
            println!();
        }
    }
    assert!(same > 1000, "compared {same}");
    println!("SAME bits in {same} steps");
}
