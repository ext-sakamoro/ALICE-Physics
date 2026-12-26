//! The recorded steps of a run once more, alone: what each part of a step works and how long it takes.
//!
//! Arguments: the recording; `as-is`, `shared` (less work, the same bits), `double` (the pairs in doubles) or
//! `passes` (what each pass of the constraints still changes). Every step begins from the recorded bits; with the
//! first two it must end in the recorded ones, `double` says how far from them it ends.
use alice_physics_core::fluid::{Fluid, FluidConfig, FrictionCoefficient};
use alice_physics_core::math::{Fix128, QuatFix, Vec3Fix};
use alice_physics_core::sdf_collider::{ClosureSdf, SdfCollider};
use alice_physics_core::tally::{take, PARTS, WAY, WORK};
use std::sync::atomic::Ordering::Relaxed;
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

fn farthest(a: &[Vec3Fix], b: &[Vec3Fix]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(a, b)| (*a - *b).length_squared().to_f64().sqrt())
        .fold(0.0, f64::max)
}

/// From every recorded state one step with 0 to 8 passes: how far its end is from that with one pass less, and
/// from that with 32.
fn passes(fluid: &mut Fluid, states: &[Vec<Vec3Fix>], groups: &[(&str, Vec<usize>)]) {
    WAY.store(1, Relaxed);
    let mut compared = 0;
    for (name, steps) in groups {
        let mut moved = vec![Vec::new(); 9];
        let mut left = vec![Vec::new(); 9];
        let mut dense = vec![Vec::new(); 9];
        for &k in steps.iter().step_by(4) {
            let mut end = |passes: usize| {
                fluid.config.iterations = passes;
                fluid.positions.copy_from_slice(&states[k][..N]);
                fluid.velocities.copy_from_slice(&states[k][N..]);
                fluid.step(Fix128::from_ratio(1, 60)).expect("no walls");
                // the densities of the last pass, before its corrections
                let most = fluid
                    .densities
                    .iter()
                    .map(|d| d.to_f64())
                    .fold(0.0, f64::max);
                (fluid.positions.clone(), most / 1000.0 - 1.0)
            };
            let last = end(32).0;
            let mut before = end(1).0;
            for passes in 2..=8 {
                let (now, over) = end(passes);
                moved[passes].push(farthest(&now, &before) * 1000.0);
                left[passes].push(farthest(&now, &last) * 1000.0);
                dense[passes].push(over);
                before = now;
                compared += 1;
            }
        }
        for passes in 2..=8 {
            let middle = |v: &mut Vec<f64>| {
                v.sort_by(f64::total_cmp);
                (v[v.len() / 2], v[v.len() - 1])
            };
            println!(
                "PASSES {name} {passes} moves_mm {:?} from_32_mm {:?} over_density_before_last {:?}",
                middle(&mut moved[passes]),
                middle(&mut left[passes]),
                middle(&mut dense[passes])
            );
        }
    }
    assert!(compared > 0, "nothing compared");
    println!("SAME method, {compared} ends compared");
}

fn main() {
    let file = std::env::args().nth(1).expect("the recording");
    let all = std::fs::read(file).expect("read");
    let words: Vec<String> = std::env::args().skip(2).collect();
    assert!(!words.is_empty(), "the ways");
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
    for word_of in &words {
        let way = ["as-is", "shared", "double", "passes"]
            .iter()
            .position(|w| w == word_of)
            .expect("one of the ways");
        println!("WAY {word_of}");
        if way == 3 {
            passes(&mut fluid, &states, &groups);
            fluid.config.iterations = 4;
            println!("PASSES done");
            continue;
        }
        let mut same = 0usize;
        let mut digest = 0xcbf2_9ce4_8422_2325_u64;
        let mut apart = [0.0_f64; 2];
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
                    WAY.store(way, Relaxed);
                    take();
                    let begin = Instant::now();
                    fluid.step(Fix128::from_ratio(1, 60)).expect("no walls");
                    spent.push(begin.elapsed().as_nanos() as f64 / 1e6);
                    let (c, t) = take();
                    digest = (digest ^ hash(&fluid)).wrapping_mul(0x0000_0100_0000_01B3);
                    if way == 2 {
                        let ended = (fluid.positions.clone(), fluid.velocities.clone());
                        WAY.store(1, Relaxed);
                        fluid.positions.copy_from_slice(&states[k][..N]);
                        fluid.velocities.copy_from_slice(&states[k][N..]);
                        fluid.step(Fix128::from_ratio(1, 60)).expect("no walls");
                        apart[0] = apart[0].max(farthest(&ended.0, &fluid.positions));
                        apart[1] = apart[1].max(farthest(&ended.1, &fluid.velocities));
                    }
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
        println!("DIGEST {word_of} {digest:016x} over {same} steps");
        println!(
        "SAME bits in {same} steps, way {word_of}, apart at most {:e} m and {:e} m/s in one step",
        apart[0], apart[1]
    );
    }
}
