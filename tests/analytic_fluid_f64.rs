//! The fluid in doubles against what does not come from it: the momentum, the count of all pairs, closed forms, and
//! the same step worked out from the equations with a bound for every number.
//!
//! oracle: `fluid_f64/reference.rs` writes one step from the equations in the MODEL of the module `fluid`, over all
//! pairs, and carries every rounding of a step along (`fluid_f64/ball.rs`). So the bound of a comparison is known
//! before the comparison is made. The momentum's bound is a formula in the number of particles.
//!
//! Author: Moroya Sakamoto
#![cfg(feature = "std")]
#![allow(
    clippy::disallowed_methods,
    reason = "analytic reference: one step evaluated in f64 with an error bound, outside the engine"
)]

#[path = "fluid_f64/ball.rs"]
mod ball;
#[path = "fluid_f64/reference.rs"]
mod reference;
#[path = "fluid_f64/under.rs"]
mod under;

use alice_physics_core::fluid::{Fluid, FluidConfig};
use alice_physics_core::fluid_boundary_map::BoundaryMap;
use alice_physics_core::math::{Fix128, QuatFix, Vec3Fix};
use alice_physics_core::sdf_collider::{ClosureSdf, SdfCollider};
use reference::{between, Floor, Law, Settings, KERNEL, PASSES, SPACING, V};
use std::sync::OnceLock;
use under::Under;

/// The scene of every test: the body's own viscosity and cohesion, the softening of the crate's default
const USUAL: Settings = Settings {
    gravity: -7.6,
    viscosity: 1.0,
    cohesion: 0.01,
    softening: 0.01,
    height: 0.0,
    in_field: false,
};
/// spacings of the floor to every side, below and above it
const SIDE: i64 = 15;
const UNDER: i64 = 3;
const OVER: i64 = 4;

fn fix(x: f64) -> Fix128 {
    Fix128::from_f64(x)
}

fn vec3(v: V) -> Vec3Fix {
    Vec3Fix::new(fix(v[0]), fix(v[1]), fix(v[2]))
}

fn f64s(v: Vec3Fix) -> V {
    [v.x.to_f64(), v.y.to_f64(), v.z.to_f64()]
}

/// A level floor whose height is given by the solid's position, or written into the field's own formula
fn floor_at(height: f64, in_field: bool) -> SdfCollider {
    let inside = if in_field { height as f32 } else { 0.0 };
    let outside = if in_field { 0.0 } else { height };
    SdfCollider::new_static(
        Box::new(ClosureSdf::new(
            move |_, y, _| y - inside,
            |_, _, _| (0.0, 1.0, 0.0),
        )),
        Vec3Fix::new(Fix128::ZERO, fix(outside), Fix128::ZERO),
        QuatFix::IDENTITY,
    )
    .expect("a field without walls")
}

fn spacing() -> Fix128 {
    Fix128::from_ratio(53, 1000)
}

fn config(of: &Settings) -> FluidConfig {
    let s = spacing();
    let ratio = |x: f64| Fix128::from_ratio((x * 1000.0).round() as i64, 1000);
    FluidConfig {
        kernel_radius: s + s,
        rest_spacing: s,
        particle_mass: FluidConfig::lattice_mass(Fix128::from_int(1000), s + s, s),
        substeps: 1,
        iterations: PASSES,
        gravity: Vec3Fix::new(Fix128::ZERO, ratio(of.gravity), Fix128::ZERO),
        viscosity: ratio(of.viscosity),
        surface_tension: ratio(of.cohesion),
        epsilon: ratio(of.softening),
        vorticity_strength: Fix128::ZERO,
        ..FluidConfig::default()
    }
}

/// The corners of the floor's box
fn corners() -> (Vec3Fix, Vec3Fix) {
    let at = |n: i64| spacing() * Fix128::from_int(n);
    (
        Vec3Fix::new(at(-SIDE), at(-UNDER), at(-SIDE)),
        Vec3Fix::new(at(SIDE), at(OVER), at(SIDE)),
    )
}

/// The nodes of the crate's map of the floor, for a step that takes them as they are
#[allow(dead_code)]
struct Nodes {
    lo: V,
    inv: f64,
    dims: [usize; 3],
    nodes: Vec<[f64; 4]>,
}

#[allow(dead_code)]
fn map() -> &'static Nodes {
    static MAP: OnceLock<Nodes> = OnceLock::new();
    MAP.get_or_init(|| {
        let (lo, hi) = corners();
        let step = spacing() / Fix128::from_int(4);
        let rest = Fix128::from_int(1000);
        let map = BoundaryMap::from_sdf(
            &floor_at(0.0, false),
            lo,
            hi,
            step,
            rest,
            spacing() + spacing(),
        )
        .expect("a field without walls");
        let count = |a: i64, b: i64| (4 * (b - a) + 1) as usize;
        let dims = [count(-SIDE, SIDE), count(-UNDER, OVER), count(-SIDE, SIDE)];
        let at = |n: usize| step * Fix128::from_int(n as i64);
        let mut nodes = Vec::with_capacity(dims.iter().product());
        for a in 0..dims[0] {
            for b in 0..dims[1] {
                for c in 0..dims[2] {
                    let (rho, grad) = map.sample(lo + Vec3Fix::new(at(a), at(b), at(c)));
                    let g = f64s(grad);
                    nodes.push([rho.to_f64(), g[0], g[1], g[2]]);
                }
            }
        }
        Nodes {
            lo: f64s(lo),
            inv: (Fix128::ONE / step).to_f64(),
            dims,
            nodes,
        }
    })
}

/// A block of `n[0] x n[1] x n[2]` particles, `low` above the floor, none of them exactly on the lattice
fn block(n: [usize; 3], low: f64, shake: f64) -> Vec<V> {
    let mut seed = 7_u64;
    let mut random = || {
        seed = seed
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((seed >> 33) as f64 / (1_u64 << 31) as f64 - 0.5) * shake
    };
    let mut out = Vec::new();
    for b in 0..n[1] {
        for a in 0..n[0] {
            for c in 0..n[2] {
                let at = |k: usize, n: usize| (k as f64 - (n as f64 - 1.0) / 2.0) * SPACING;
                out.push([
                    at(a, n[0]) + random(),
                    low + b as f64 * SPACING + random(),
                    at(c, n[2]) + random(),
                ]);
            }
        }
    }
    out
}

/// One run: its name, the numbers it starts from, how many steps
struct Run {
    name: &'static str,
    x: Vec<V>,
    v: Vec<V>,
    steps: usize,
}

/// Bodies of 250 and of 60: let go close to the floor, thrown at it, and in the air where nothing touches it
fn runs() -> Vec<Run> {
    let thrown = |n: usize| -> Vec<V> {
        (0..n)
            .map(|i| [1.0, -4.0 + 0.002 * i as f64, 0.5 - 0.003 * i as f64])
            .collect()
    };
    let (whole, some) = ([5, 10, 5], [4, 5, 3]);
    vec![
        Run {
            name: "let go, 250",
            x: block(whole, 0.03, 1e-3),
            v: vec![[0.0; 3]; 250],
            steps: 28,
        },
        Run {
            name: "thrown, 250",
            x: block(whole, 0.06, 4e-3),
            v: thrown(250),
            steps: 16,
        },
        Run {
            name: "in the air, 250",
            x: block(whole, 0.90, 4e-3),
            v: thrown(250).iter().map(|v| [v[0], 0.0, v[2]]).collect(),
            steps: 12,
        },
        Run {
            name: "let go, 60",
            x: block(some, 0.03, 1e-3),
            v: vec![[0.0; 3]; 60],
            steps: 28,
        },
        Run {
            name: "thrown, 60",
            x: block(some, 0.06, 4e-3),
            v: thrown(60),
            steps: 16,
        },
    ]
}

fn start(run: &Run, of: &Settings) -> Under {
    Under::new(&config(of), of, &run.x, &run.v).expect("a body this law takes")
}

fn step(body: &mut Under) {
    body.step().expect("a step inside every limit");
    let far = SIDE as f64 * SPACING;
    assert!(
        body.places()
            .iter()
            .all(|p| p[0].abs() < far && p[2].abs() < far && p[1] < 5.0),
        "a centre beyond the floor of this test"
    );
}

/// The change of the summed speed is the weight and what the floor gave, within the bound of the roundings:
/// `(1583 + 49.44 n) u` m/s on a level axis and `(1783 + 159.2 n) u` upright, for one substep of 1/60 s, four
/// passes, this kernel and rest density
#[test]
fn momentum_changes_by_the_weight_and_by_what_the_floor_gave() {
    let mut steps = 0;
    let mut wrong = 0;
    for run in runs() {
        let mut body = start(&run, &USUAL);
        let n = run.x.len();
        let count = Fix128::from_int(n as i64);
        let mass = config(&USUAL).particle_mass;
        let sum = |v: &[V]| v.iter().fold(Vec3Fix::ZERO, |a, v| a + vec3(*v));
        let level = (1583.0 + 49.44 * n as f64) * ball::U;
        let bound = [level, (1783.0 + 159.2 * n as f64) * ball::U, level];
        let mut worst = [0.0_f64; 3];
        let mut touched = 0;
        for _ in 0..run.steps {
            let before = sum(&body.speeds());
            step(&mut body);
            let given = body.given();
            touched += usize::from(given[1] != 0.0);
            let left = (sum(&body.speeds()) - before) * (Fix128::ONE / count)
                - Vec3Fix::new(
                    Fix128::ZERO,
                    config(&USUAL).gravity.y / Fix128::from_int(60),
                    Fix128::ZERO,
                )
                - vec3(given) * (Fix128::ONE / (count * mass));
            let left = f64s(left).map(f64::abs);
            wrong += usize::from((0..3).any(|c| !(left[c] <= bound[c])));
            for (w, l) in worst.iter_mut().zip(left) {
                *w = w.max(l);
            }
            steps += 1;
        }
        println!(
            "MOMENTUM {}: worst {worst:?} m/s of {bound:?}, the floor gave in {touched} of {} steps",
            run.name, run.steps
        );
        assert_eq!(
            touched == 0,
            run.name.starts_with("in the air"),
            "the floor's part in {}",
            run.name
        );
    }
    println!("MOMENTUM steps {steps}, over the bound {wrong}");
    assert!(steps > 0 && wrong == 0, "{wrong} of {steps} steps");
}

/// In every pass, and in viscosity and cohesion, the step uses exactly the pairs that all pairs counted without a list
/// show nearer than the kernel
#[test]
fn every_pair_within_the_kernel_is_used() {
    let floor = Floor::new();
    let (mut counted, mut wrong, mut worst) = (0, 0, 0);
    for run in runs() {
        let mut body = start(&run, &USUAL);
        for at in 0..run.steps {
            let (x, v) = (body.places(), body.speeds());
            step(&mut body);
            let Ok(all) = reference::step(Law::Doubles, &x, &v, &USUAL, &floor) else {
                continue;
            };
            for (pass, (used, [few, most])) in body.pairs().into_iter().zip(all.pairs).enumerate() {
                counted += most;
                let off = few.saturating_sub(used).max(used.saturating_sub(most));
                if off > 0 && wrong == 0 {
                    println!(
                        "PAIRS {} step {at} pass {pass}: used {used}, there are {few} to {most}",
                        run.name
                    );
                }
                wrong += usize::from(off > 0);
                worst = worst.max(off);
            }
        }
    }
    println!("PAIRS counted {counted}, passes with another number {wrong}, at most {worst} off");
    assert!(counted > 0 && wrong == 0, "{wrong} passes");
}

/// One step from the same state in both laws: places and speeds are no farther apart than the roundings of both steps
/// allow, and each stands within its own bound of the equations. A state with a centre so near to the floor that the
/// roundings decide about the contact is left out.
#[test]
fn one_step_from_the_same_state_agrees_with_the_step_in_fixed_point() {
    let floor = Floor::new();
    let (lo, hi) = corners();
    let (mut judged, mut aside, mut deepest) = (0, 0, 0.0_f64);
    // for places and speeds: steps over the bound, the largest distance, the largest bound, the largest share of a bound
    let mut seen = [(0, 0.0_f64, 0.0_f64, 0.0_f64); 2];
    let mut own = [0; 2];
    for run in runs() {
        let mut body = start(&run, &USUAL);
        let mut today = Fluid::new(run.x.iter().map(|p| vec3(*p)).collect(), config(&USUAL))
            .with_sdf_body(floor_at(0.0, false), lo, hi)
            .expect("a field without walls");
        for at in 0..run.steps {
            let (x, v) = (body.places(), body.speeds());
            step(&mut body);
            let of = |law| reference::step(law, &x, &v, &USUAL, &floor);
            let (fixed, doubles) = match (of(Law::Fixed), of(Law::Doubles)) {
                (Ok(a), Ok(b)) => (a, b),
                (Err(why), _) | (_, Err(why)) => {
                    println!("LEFT OUT {} step {at}: {why}", run.name);
                    aside += 1;
                    continue;
                }
            };
            judged += 1;
            deepest = deepest.max(doubles.deepest);
            today.positions = x.iter().map(|p| vec3(*p)).collect();
            today.velocities = v.iter().map(|p| vec3(*p)).collect();
            today
                .step(Fix128::from_ratio(1, 60))
                .expect("a step of the law in fixed point");
            let there: [Vec<V>; 2] = [
                today.positions.iter().map(|p| f64s(*p)).collect(),
                today.velocities.iter().map(|p| f64s(*p)).collect(),
            ];
            let here = [body.places(), body.speeds()];
            for (which, seen) in seen.iter_mut().enumerate() {
                // the bound first, then the comparison
                let bound = between(&fixed, &doubles, which == 0);
                let mut over = false;
                for i in 0..x.len() {
                    for c in 0..3 {
                        let off = (here[which][i][c] - there[which][i][c]).abs();
                        over |= !(off <= bound[i][c]);
                        seen.1 = seen.1.max(off);
                        seen.2 = seen.2.max(bound[i][c]);
                        if off > 0.0 {
                            seen.3 = seen.3.max(off / bound[i][c]);
                        }
                        let inside = |e: &reference::Expected, x: f64| {
                            let e = if which == 0 { &e.places } else { &e.speeds };
                            e[i][c].holds(x)
                        };
                        own[0] += usize::from(!inside(&fixed, there[which][i][c]));
                        own[1] += usize::from(!inside(&doubles, here[which][i][c]));
                    }
                }
                seen.0 += usize::from(over);
            }
        }
    }
    println!("BOTH LAWS states judged {judged}, left out {aside}, deepest centre {deepest:e} m");
    for (what, (over, off, bound, share)) in ["places", "speeds"].iter().zip(seen) {
        println!("BOTH LAWS {what}: over the bound {over}, apart at most {off:e}, bound at most {bound:e}, largest share {share:e}");
    }
    println!(
        "BOTH LAWS numbers outside the bound of the equations: fixed point {}, doubles {}",
        own[0], own[1]
    );
    assert!(judged > 0 && deepest > 0.0, "nothing was compared");
    assert!(
        seen[0].0 == 0 && seen[1].0 == 0,
        "places {} and speeds {} of {judged} states over the bound",
        seen[0].0,
        seen[1].0
    );
    assert!(
        own == [0; 2],
        "numbers outside the equations' bound: {own:?}"
    );
}

/// oracle: `x_n = x_0 + n v_0 dt + g dt^2 n (n + 1) / 2`, the closed form of the symplectic step, for particles farther
/// from each other than the kernel
#[test]
fn particles_apart_from_each_other_fall_freely() {
    let x: Vec<V> = block([4, 5, 3], 0.0, 0.0)
        .iter()
        .map(|p| [p[0] * 2.5, 1.5 + p[1] * 2.5, p[2] * 2.5])
        .collect();
    let run = Run {
        name: "apart",
        v: vec![[0.5, 1.0, -0.25]; x.len()],
        x,
        steps: 30,
    };
    let mut body = start(&run, &USUAL);
    let mut worst = 0.0_f64;
    for n in 1..=run.steps {
        step(&mut body);
        assert_eq!(body.pairs(), [0; 5], "a pair in step {n}");
        let t = n as f64 / 60.0;
        let fall = USUAL.gravity * n as f64 * (n as f64 + 1.0) / 7200.0;
        for ((p, x), v) in body.places().iter().zip(&run.x).zip(&run.v) {
            for c in 0..3 {
                let there = x[c] + v[c] * t + if c == 1 { fall } else { 0.0 };
                worst = worst.max((p[c] - there).abs());
            }
        }
    }
    // each step rounds a place (under 4 m) twice and a speed (under 8 m/s) twice, which is carried on for half a second
    let bound = run.steps as f64 * ball::U * (2.0 * 4.0 + 2.0 * 8.0 * 0.5);
    println!("FALL worst {worst:e} m of {bound:e}");
    assert!(worst <= bound);
}

/// oracle: the mass is the one at which the rest lattice has the rest density, so a particle with all its neighbours
/// of the lattice reads it
#[test]
fn the_rest_lattice_reads_the_rest_density() {
    let still = Settings {
        gravity: 0.0,
        viscosity: 0.0,
        cohesion: 0.0,
        ..USUAL
    };
    let run = Run {
        name: "lattice",
        x: block([5, 10, 5], 1.0, 0.0),
        v: vec![[0.0; 3]; 250],
        steps: 1,
    };
    let mut body = start(&run, &still);
    step(&mut body);
    let (mut inner, mut worst) = (0, 0.0_f64);
    for (p, rho) in run.x.iter().zip(body.densities()) {
        let within = |x: f64, middle: f64, n: f64| (x - middle).abs() < (n - 2.0) / 2.0 * SPACING;
        if within(p[0], 0.0, 5.0)
            && within(p[2], 0.0, 5.0)
            && within(p[1], 1.0 + 4.5 * SPACING, 10.0)
        {
            inner += 1;
            worst = worst.max((rho - 1000.0).abs());
        }
    }
    // the mass comes from the fixed-point kernel, whose constant is 8.0e-12 of its size too small; the rest is the
    // rounding of 27 terms and of places near 1 m in distances of 0.05 m
    let bound = 1000.0 * 8.1e-12;
    println!("LATTICE {inner} inner particles, worst {worst:e} kg/m^3 of {bound:e}");
    assert_eq!(inner, 72, "the inner particles");
    assert!(worst <= bound);
}

/// oracle: one particle alone and the floor. Its density is its own share `m W(0)` and the floor's, its multiplier
/// `-(rho / rho_0 - 1) / (g^2 + softening)` with the floor's slope `g`, and it goes by the product of the two, four
/// times: a recursion in one number
#[test]
fn a_single_drop_is_pushed_out_of_the_floor_as_the_multiplier_says() {
    let floor = Floor::new();
    let own = {
        let w = 315.0 / (64.0 * std::f64::consts::PI * KERNEL.powi(9));
        reference::mass() * w * KERNEL.powi(6)
    };
    let soft = USUAL.softening * reference::lattice_squares();
    let (mut worst, mut out) = (0.0_f64, 0);
    for down in [3.4, 3.8, 4.0, 4.4] {
        let run = Run {
            name: "drop",
            x: vec![[0.0, 0.004, 0.0]],
            v: vec![[0.0, -down, 0.0]],
            steps: 1,
        };
        let mut y = 0.004 + (-down + USUAL.gravity / 60.0) / 60.0;
        for _ in 0..PASSES {
            let [rho, slope] = floor
                .read(ball::Ball::exact(y))
                .expect("above the lower end")
                .map(|b| b.v);
            let over = ((own + rho) / 1000.0 - 1.0).max(0.0);
            let slope = slope / 1000.0;
            y -= slope * over / (slope * slope + soft);
        }
        let mut body = start(&run, &USUAL);
        step(&mut body);
        let (is, speed) = (body.places()[0][1], body.speeds()[0][1]);
        let there = if y > 0.0 {
            (y, (y - 0.004) * 60.0)
        } else {
            (0.0, 0.0)
        };
        println!("DROP {down} m/s: at {is} m with {speed} m/s, the recursion says {there:?}");
        out += usize::from(y > 0.0);
        worst = worst
            .max((is - there.0).abs())
            .max((speed - there.1).abs() / 60.0);
    }
    // the floor's numbers carry 1e-13 of their size, the four passes at most a factor of a thousand
    println!("DROP worst {worst:e} m, {out} of 4 end above the floor");
    assert!(out > 0, "no drop ends above the floor");
    assert!(worst <= 1e-10);
}

/// The bits of the ends, the same on every target. The first is the body let go, the second the one thrown.
const ENDS: [u64; 2] = [0; 2];

#[test]
fn the_ends_have_the_pinned_bits() {
    let mut is = [0; 2];
    for (is, run) in is.iter_mut().zip(runs()) {
        let mut body = start(&run, &USUAL);
        for _ in 0..run.steps {
            step(&mut body);
        }
        let mut h = 0xcbf2_9ce4_8422_2325_u64;
        for number in body.places().iter().chain(&body.speeds()).flatten() {
            for b in number.to_bits().to_le_bytes() {
                h = (h ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01B3);
            }
        }
        println!("ENDS {} {h:016x}", run.name);
        *is = h;
    }
    assert_eq!(is, ENDS, "the bits of the ends");
}
