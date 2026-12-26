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
use alice_physics_core::fluid_f64::{FluidF64, FLUID_F64_PINS, FLUID_F64_SEMANTICS_ID};
use alice_physics_core::math::{Fix128, QuatFix, Vec3Fix};
use alice_physics_core::sdf_collider::{ClosureSdf, SdfCollider};
use ball::U;
use reference::{between, Floor, Law, Settings, SPACING, V};
use sha2::{Digest, Sha256};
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
// one kernel radius: below it the lowest nodes go on, above it there is nothing
const UNDER: i64 = 2;
const OVER: i64 = 2;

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

/// As a caller makes it: from the law's own configuration, with the four settings that are the caller's
fn config(of: &Settings) -> FluidConfig {
    let ratio = |x: f64| Fix128::from_ratio((x * 1000.0).round() as i64, 1000);
    FluidConfig {
        gravity: Vec3Fix::new(Fix128::ZERO, ratio(of.gravity), Fix128::ZERO),
        viscosity: ratio(of.viscosity),
        surface_tension: ratio(of.cohesion),
        epsilon: ratio(of.softening),
        ..FluidF64::config()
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
            Fix128::from_ratio(106, 1000),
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

/// Bodies of 250 and of 60: let go close to the floor, thrown at it, and in the air where nothing touches it, 60 of
/// them in two halves that fly at each other
fn runs() -> Vec<Run> {
    let thrown = |n: usize| -> Vec<V> {
        (0..n)
            .map(|i| [0.6, -1.5 + 0.001 * i as f64, 0.3 - 0.002 * i as f64])
            .collect()
    };
    let (whole, some) = ([5, 10, 5], [4, 5, 3]);
    let halves: Vec<V> = block(some, 0.90, 4e-3)
        .iter()
        .map(|p| [p[0] + 0.055 * p[0].signum(), p[1], p[2]])
        .collect();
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
        // after the first step the nearest of the two halves stand just beyond the list's reach, after the next one
        // within the kernel: a list kept too long lacks them
        Run {
            name: "in the air, 60 in two halves that meet",
            v: halves.iter().map(|p| [-p[0].signum(), 0.0, 0.0]).collect(),
            x: halves,
            steps: 12,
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

/// A body so fast that its first step carries it far below the floor's column, and the pushes throw it apart
fn far_outside() -> Run {
    Run {
        name: "at 60 m/s into the floor, 60",
        x: block([4, 5, 3], 0.03, 4e-3),
        v: vec![[0.0, -60.0, 0.0]; 60],
        steps: FAR_STEPS,
    }
}
const FAR_STEPS: usize = 1;

/// The change of the summed speed is the weight and what the floor gave, within the bound of the roundings, which is
/// worked out for every step from the sizes that the equations give it (`reference::Sizes::momentum`)
#[test]
fn momentum_changes_by_the_weight_and_by_what_the_floor_gave() {
    let floor = Floor::new();
    let mut steps = 0;
    let mut wrong = 0;
    for run in runs().into_iter().chain([far_outside()]) {
        let mut body = start(&run, &USUAL);
        let n = run.x.len();
        let count = Fix128::from_int(n as i64);
        let mass = config(&USUAL).particle_mass;
        let sum = |v: &[V]| v.iter().fold(Vec3Fix::ZERO, |a, v| a + vec3(*v));
        let (mut worst, mut largest, mut share) = ([0.0_f64; 3], [0.0_f64; 2], 0.0_f64);
        let mut touched = 0;
        for _ in 0..run.steps {
            let (x, v) = (body.places(), body.speeds());
            let before = sum(&v);
            step(&mut body);
            let [level, upright] = reference::step(Law::Doubles, &x, &v, &USUAL, &floor)
                .expect("a state that can be judged")
                .sizes
                .momentum(n);
            let bound = [level, upright, level];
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
            for c in 0..3 {
                worst[c] = worst[c].max(left[c]);
                share = share.max(left[c] / bound[c]);
            }
            largest = [largest[0].max(level), largest[1].max(upright)];
            steps += 1;
        }
        println!(
            "MOMENTUM {}: worst {worst:?} m/s, bounds up to {largest:?} level and upright, largest share {share}, the floor gave in {touched} of {} steps",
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

/// How many steps of all runs are judged and how many are left out because a centre stands so near to the floor that the
/// roundings decide about the contact
const JUDGED: [usize; 2] = [112, 0];

/// In every pass, and in viscosity and cohesion, the step uses exactly the pairs that all pairs counted without a list
/// show nearer than the kernel
#[test]
fn every_pair_within_the_kernel_is_used() {
    let floor = Floor::new();
    let (mut counted, mut wrong, mut worst) = (0, 0, 0);
    let (mut judged, mut aside) = (0, 0);
    for run in runs() {
        let mut body = start(&run, &USUAL);
        for at in 0..run.steps {
            let (x, v) = (body.places(), body.speeds());
            step(&mut body);
            let all = match reference::step(Law::Doubles, &x, &v, &USUAL, &floor) {
                Ok(all) => all,
                Err(why) => {
                    println!("PAIRS left out {} step {at}: {why}", run.name);
                    aside += 1;
                    continue;
                }
            };
            judged += 1;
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
    println!("PAIRS counted {counted} in {judged} steps, left out {aside}, passes with another number {wrong}, at most {worst} off");
    assert_eq!([judged, aside], JUDGED, "the steps judged");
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
    // the largest share of a bound at a centre the floor stopped, and that of all others, places and speeds
    let (mut top, mut others) = ((0.0_f64, String::new()), [0.0_f64; 2]);
    // the same with the allowances as they were set by hand: numbers outside, the largest share of a bound now and then
    let (mut former, mut shares) = (0, [0.0_f64; 2]);
    let mut skipped = 0;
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
            // below the floor's box the law in fixed point reads nothing
            assert!(fixed.lowest < UNDER as f64 * SPACING);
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
            // the wider set may leave a state undecided that the narrower one judges: counted, not compared
            let hand = match reference::by_hand(|| (of(Law::Fixed), of(Law::Doubles))) {
                (Ok(a), Ok(b)) => Some([a, b]),
                _ => None,
            };
            skipped += usize::from(hand.is_none());
            for (which, seen) in seen.iter_mut().enumerate() {
                // the bound first, then the comparison
                let bound = between(&fixed, &doubles, which == 0);
                let wide = hand.as_ref().map(|[a, b]| between(a, b, which == 0));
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
                        let part = if off > 0.0 { off / bound[i][c] } else { 0.0 };
                        if which == 0 && c == 1 && fixed.places[i][1].v == 0.0 {
                            if part > top.0 {
                                top = (
                                    part,
                                    format!(
                                        "{} step {at} particle {i}, apart {off:e}, radii {:e} and {:e}",
                                        run.name, fixed.places[i][1].r, doubles.places[i][1].r
                                    ),
                                );
                            }
                        } else {
                            others[which] = others[which].max(part);
                        }
                        let inside = |e: &reference::Expected, x: f64| {
                            let e = if which == 0 { &e.places } else { &e.speeds };
                            e[i][c].holds(x)
                        };
                        own[0] += usize::from(!inside(&fixed, there[which][i][c]));
                        own[1] += usize::from(!inside(&doubles, here[which][i][c]));
                        let share = |e: &reference::Expected| {
                            let e = if which == 0 { &e.places } else { &e.speeds };
                            let off = (here[which][i][c] - e[i][c].v).abs();
                            if off > 0.0 {
                                off / e[i][c].r
                            } else {
                                0.0
                            }
                        };
                        shares[0] = shares[0].max(share(&doubles));
                        if let (Some([a, b]), Some(wide)) = (&hand, &wide) {
                            former += usize::from(!(off <= wide[i][c]))
                                + usize::from(!inside(a, there[which][i][c]))
                                + usize::from(!inside(b, here[which][i][c]));
                            shares[1] = shares[1].max(share(b));
                        }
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
    println!(
        "BOTH LAWS largest share at a stopped centre {:e}: {}",
        top.0, top.1
    );
    println!(
        "BOTH LAWS largest share of all others: places {:e}, speeds {:e}",
        others[0], others[1]
    );
    println!(
        "BOTH LAWS doubles, largest share of the equations' bound {:e}, with the allowances by hand {:e}",
        shares[0], shares[1]
    );
    println!(
        "FORMER E: {} compared, {skipped} skipped, {former} numbers outside, {}",
        judged - skipped,
        verdict(former == 0)
    );
    println!(
        "NEW E: {judged} compared, {aside} left out, {} outside",
        seen[0].0 + seen[1].0 + own[0] + own[1]
    );
    assert_eq!([judged, aside], JUDGED, "the steps judged");
    assert!(deepest > 0.0, "no centre touched the floor");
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

/// What the derived allowance of the floor's column makes of the bound between the two laws: at every node, and at the
/// number whose bound grew most and the one whose bound is largest. A print beside the comparison above; it judges only
/// that something was compared
#[test]
#[ignore = "diagnostic: a print of two bounds, run by name"]
fn the_bound_with_the_floors_allowance_by_hand_and_derived() {
    let floor = Floor::new();
    let hand = floor.rows_by_hand();
    for (k, (a, b)) in hand.rows.iter().zip(&floor.rows).enumerate() {
        println!(
            "ALLOWANCE node {}: density {:e} by hand {:e}, slope {:e} by hand {:e}",
            k as i64 - reference::LOW,
            b[0].r,
            a[0].r,
            b[1].r,
            a[1].r
        );
    }
    for (which, what) in ["places", "speeds"].iter().enumerate() {
        let (mut most, mut grown, mut numbers) = ([0.0_f64; 2], (0.0_f64, String::new()), 0);
        for run in runs() {
            let mut body = start(&run, &USUAL);
            for at in 0..run.steps {
                let (x, v) = (body.places(), body.speeds());
                step(&mut body);
                let bound = |floor: &Floor| {
                    let of = |law| reference::step(law, &x, &v, &USUAL, floor).expect("judged");
                    between(&of(Law::Fixed), &of(Law::Doubles), which == 0)
                };
                let (before, after) = (bound(&hand), bound(&floor));
                for (i, (before, after)) in before.iter().zip(&after).enumerate() {
                    for (axis, (before, after)) in before.iter().zip(after).enumerate() {
                        numbers += 1;
                        most = [most[0].max(*before), most[1].max(*after)];
                        if after / before > grown.0 {
                            grown = (
                                after / before,
                                format!("{} step {at} particle {i} axis {axis}: {before:e} by hand, {after:e} derived", run.name),
                            );
                        }
                    }
                }
            }
        }
        println!("ALLOWANCE {what}: {numbers} bounds, largest {:e} by hand and {:e} derived; grown most, {} times, at {}", most[0], most[1], grown.0, grown.1);
        assert!(numbers > 0);
    }
}

/// No size of a place in the floor, of a speed or of a push is too large: a step far beyond every one a body at play
/// has is taken, uses every pair and stands within the bound of the equations
#[test]
fn a_step_far_beyond_all_usual_sizes_is_as_the_equations_say() {
    let floor = Floor::new();
    let run = far_outside();
    let mut body = start(&run, &USUAL);
    let (mut outside, mut wrong) = (0, 0);
    for at in 0..run.steps {
        let (x, v) = (body.places(), body.speeds());
        step(&mut body);
        let all = reference::step(Law::Doubles, &x, &v, &USUAL, &floor)
            .expect("a state that can be judged");
        println!(
            "FAR step {at}: read down to {} m, {:?}",
            all.lowest, all.sizes
        );
        assert!(
            at > 0 || all.lowest > UNDER as f64 * SPACING,
            "not below the column"
        );
        println!("FAR step {at}: pairs {:?}", body.pairs());
        for (used, [few, most]) in body.pairs().into_iter().zip(all.pairs) {
            wrong += usize::from(used < few || used > most);
        }
        for (is, there) in [(body.places(), &all.places), (body.speeds(), &all.speeds)] {
            for (is, there) in is.iter().zip(there) {
                outside += (0..3).filter(|c| !there[*c].holds(is[*c])).count();
            }
        }
    }
    println!(
        "FAR numbers outside the bound {outside}, passes with another number of pairs {wrong}"
    );
    assert!(outside == 0 && wrong == 0);
}

/// From the kernel radius under the floor on, the density is the same at every depth: a centre alone is pushed by
/// nothing there, and reads the same 1 m down as 0.2 m down, bit for bit
#[test]
fn deep_in_the_floor_the_density_stays() {
    let read = |down: f64| {
        let run = Run {
            name: "deep",
            x: vec![[0.0, 0.0, 0.0]],
            v: vec![[0.0, -60.0 * down, 0.0]],
            steps: 1,
        };
        let mut body = start(&run, &USUAL);
        step(&mut body);
        body.densities()[0]
    };
    let there = read(0.2);
    // its own share and the floor's
    assert!(there > 1000.0 && there < 1400.0, "{there} kg/m^3");
    let others = [0.11, 0.3, 0.6, 1.0, 100.0].map(read);
    println!("DEEP {there} kg/m^3, elsewhere {others:?}");
    assert!(others.iter().all(|o| o.to_bits() == there.to_bits()));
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

/// The density inside the rest lattice spread by a millionth (kg/m^3), from the formulas with 60 digits:
/// `1000 S(s (1 + 1e-6)) / S(s)` with `S(s) = h^6 + 6 (h^2 - s^2)^3 + 12 (h^2 - 2 s^2)^3 + 8 (h^2 - 3 s^2)^3`
const LATTICE: f64 = 999.996_836_368_818_2;
/// What the crate's mass adds to it. The mass is `1000 / (W S)` with the density kernel's constant `W` in fixed point:
/// `h^9 = 1.7e-9` keeps ten digits on the grid of `2^-64`, so `W` is `7.976e-12` of its size too small and the mass as
/// much too large. Worked out in whole numbers from the crate's rounding rules, not from a print
const LATTICE_OFFSET: f64 = 7.976_094e-9;
/// The rounding of the step's density: 27 terms, places near 1 m in distances of 0.05 m, the constants and the mass.
/// Every operation carries its own half unit and the errors of what goes into it, each at its worst and none against
/// another
const LATTICE_ROUNDING: f64 = 3.67e-11;

fn verdict(holds: bool) -> &'static str {
    if holds {
        "passed"
    } else {
        "red"
    }
}

/// oracle: the mass is the one at which the rest lattice has the rest density. The lattice is drawn apart by a millionth,
/// so its density lies a little below and nothing is pushed; an inner particle reads
/// `rho_0 sum (h^2 - k s'^2)^3 / sum (h^2 - k s^2)^3` over its 6, 12 and 8 neighbours and itself. No correction happens
/// in this scene, so it says nothing about the corrections
#[test]
fn the_rest_lattice_reads_the_rest_density() {
    let still = Settings {
        gravity: 0.0,
        viscosity: 0.0,
        cohesion: 0.0,
        ..USUAL
    };
    let wider = 1.0 + 1e-6;
    let there = LATTICE + LATTICE_OFFSET;
    let run = Run {
        name: "lattice",
        x: block([5, 10, 5], 0.0, 0.0)
            .iter()
            .map(|p| [p[0] * wider, 1.0 + p[1] * wider, p[2] * wider])
            .collect(),
        v: vec![[0.0; 3]; 250],
        steps: 1,
    };
    let mut body = start(&run, &still);
    step(&mut body);
    // the literal and its offset are rounded once each and once together
    let bound = LATTICE_ROUNDING + 1000.0 * 1.5 * U;
    let (mut inner, mut outside, mut worst, mut former) = (0, 0, 0.0_f64, 0.0_f64);
    for (p, rho) in run.x.iter().zip(body.densities()) {
        let within = |x: f64, middle: f64, n: f64| (x - middle).abs() < (n - 2.0) / 2.0 * SPACING;
        if within(p[0], 0.0, 5.0)
            && within(p[2], 0.0, 5.0)
            && within(p[1], 1.0 + 4.5 * SPACING, 10.0)
        {
            inner += 1;
            worst = worst.max((rho - there).abs());
            outside += usize::from(!((rho - there).abs() <= bound));
            former = former.max((rho - LATTICE).abs());
        }
    }
    println!(
        "LATTICE {inner} inner particles at {there} kg/m^3, worst {worst:e} kg/m^3 of {bound:e}"
    );
    println!(
        "FORMER LATTICE: {inner} compared, 0 skipped, without the offset worst {former:e} of 8.1e-9, {}",
        verdict(former <= 8.1e-9)
    );
    println!("NEW LATTICE: {inner} compared, {outside} outside");
    assert_eq!(inner, 72, "the inner particles");
    assert_eq!(outside, 0, "particles outside the bound");
}

/// A scene of one number: how it starts, where it ends (place in m, speed in m/s), what the crate's constants add to
/// that end, and how far roundings may take it
struct End {
    start: [f64; 2],
    end: [f64; 2],
    offset: [f64; 2],
    rounding: [f64; 2],
}

/// A drop's start (height and speed down) and its end after one step (height and speed)
///
/// oracle: one particle alone and the floor. Its density is its own share `m W(0)` and the floor's, its multiplier
/// `-(rho / rho_0 - 1) / (g^2 + softening)` with the floor's slope `g`, and it goes by the product of the two, four
/// times: a recursion in one number. The ends are worked out from the formulas with 50 digits, apart from this file and
/// from the engine. The first four are pushed in the first pass alone, the last one in all four.
///
/// The offset is the same recursion with the crate's mass (`7.976e-12` of its size too large), softening
/// (`1.595e-11`) and floor map (density `7.986e-12` too small, slope `9e-15`), which it works out in fixed point, less
/// the one with the exact numbers. The rounding: each operation of a pass at its worst from an exact place, and what
/// came into the pass times the pass's slope; no bend of the pass lies nearer than 0.8 mm.
/// It is rounded up in its third digit, which also covers the digits cut from ends and offsets (at most 1e-16 m/s).
const DROPS: [End; 5] = [
    End {
        start: [0.004, 3.4],
        end: [0.0, 0.0],
        offset: [0.0, 0.0],
        rounding: [0.0, 0.0],
    },
    End {
        start: [0.004, 3.8],
        end: [0.005_704_304_278_657_027, 0.102_258_256_719_421_6],
        offset: [-2.872_202e-12, -1.723_321e-10],
        rounding: [5.16e-15, 3.10e-13],
    },
    End {
        start: [0.004, 4.0],
        end: [0.010_852_163_937_726_391, 0.411_129_836_263_583_5],
        offset: [-3.287_929e-12, -1.972_758e-10],
        rounding: [5.63e-15, 3.38e-13],
    },
    End {
        start: [0.004, 4.4],
        end: [0.001_829_767_230_296_125, -0.130_213_966_182_232_5],
        offset: [-3.366_330e-12, -2.019_798e-10],
        rounding: [4.26e-15, 2.56e-13],
    },
    End {
        start: [0.02, 6.8],
        end: [0.004_196_651_812_656_240, -0.948_200_891_240_625_6],
        offset: [6.241_558e-12, 3.744_935e-10],
        rounding: [1.53e-14, 9.14e-13],
    },
];

#[test]
fn a_single_drop_is_pushed_out_of_the_floor_as_the_multiplier_says() {
    let (mut former, mut out, mut red) = ([0.0_f64; 2], 0, 0);
    for of in DROPS {
        let [high, down] = of.start;
        let run = Run {
            name: "drop",
            x: vec![[0.0, high, 0.0]],
            v: vec![[0.0, -down, 0.0]],
            steps: 1,
        };
        let mut body = start(&run, &USUAL);
        step(&mut body);
        let is = [body.places()[0][1], body.speeds()[0][1]];
        out += usize::from(is[0] > 0.0);
        for c in 0..2 {
            let off = (is[c] - (of.end[c] + of.offset[c])).abs();
            // the literal and its offset are rounded once each and once together
            let bound = of.rounding[c] + 2.0 * U * of.end[c].abs();
            let holds = off <= bound;
            red += usize::from(!holds);
            former[c] = former[c].max((is[c] - of.end[c]).abs());
            println!(
                "DROP {down} m/s, {}: off by {off:e} of {bound:e}, {}",
                ["place", "speed"][c],
                verdict(holds)
            );
        }
    }
    println!(
        "FORMER DROP: 10 compared, 0 skipped, without the offset worst {former:?} of 1e-11 m and 6e-10 m/s, {}",
        verdict(former[0] <= 1e-11 && former[1] <= 6e-10)
    );
    println!("DROP {out} of 5 end above the floor");
    println!("NEW DROP: 10 compared, {red} outside");
    assert_eq!(out, 4, "the drops that end above the floor");
    assert_eq!(red, 0, "numbers outside their bound");
}

/// Half the edge of a cube of eight particles at rest in the air, and after one step the same and its speed
///
/// oracle: they press each other apart and the cube stays a cube, so half its edge is a recursion in one number, worked
/// out from the formulas with 50 digits: density of the seven neighbours, both multipliers of a pair, the slope along
/// edge and both diagonals, four times; then viscosity and cohesion. The middle falls freely.
///
/// Offset and rounding as for the drops. The eight corners round independently: what came into a pass goes on times the
/// largest sum over all 24 numbers of the pass's slopes, every corner's error at its worst.
const CUBES: [End; 3] = [
    End {
        start: [0.001, 0.0],
        end: [0.017_125_110_939_350_01, 0.204_576_863_765_177_1],
        offset: [1.924_875e-13, 8.832_834e-12],
        rounding: [3.41e-14, 3.13e-12],
    },
    End {
        start: [0.004, 0.0],
        end: [0.016_512_430_161_121_678, 0.127_834_507_130_709_7],
        offset: [1.213_895e-13, 2.407_022e-12],
        rounding: [1.35e-14, 1.18e-12],
    },
    End {
        start: [0.012, 0.0],
        end: [0.016_832_649_619_286_399, 0.055_584_971_938_223_1],
        offset: [1.684_062e-13, 3.350_083e-12],
        rounding: [1.60e-15, 1.49e-13],
    },
];

#[test]
fn eight_particles_pressed_together_part_as_one_number_says() {
    let (mut former, mut red) = ([0.0_f64; 2], 0);
    for of in CUBES {
        let half = of.start[0];
        let sign = |i: usize, c: usize| if i >> c & 1 == 0 { 1.0 } else { -1.0 };
        let corner = |i: usize, of: f64, middle: f64| {
            [sign(i, 0) * of, middle + sign(i, 1) * of, sign(i, 2) * of]
        };
        let run = Run {
            name: "cube",
            x: (0..8).map(|i| corner(i, half, 1.0)).collect(),
            v: vec![[0.0; 3]; 8],
            steps: 1,
        };
        let mut body = start(&run, &USUAL);
        step(&mut body);
        let fall = USUAL.gravity / 60.0;
        let is = [body.places(), body.speeds()];
        for (c, middle) in [1.0 + fall / 60.0, fall].into_iter().enumerate() {
            let worst = |to: f64| {
                is[c]
                    .iter()
                    .enumerate()
                    .flat_map(|(i, x)| {
                        let at = corner(i, to, middle);
                        [0, 1, 2].map(|k| (x[k] - at[k]).abs())
                    })
                    .fold(0.0, f64::max)
            };
            let off = worst(of.end[c] + of.offset[c]);
            // the literal as for the drops; upright the middle and its sum with the half edge, both near 1 m or
            // below 0.34 m/s
            let bound = of.rounding[c] + 2.0 * U * of.end[c] + [2.0, 1.0][c] * U;
            let holds = off <= bound;
            red += usize::from(!holds);
            former[c] = former[c].max(worst(of.end[c]));
            println!(
                "CUBE {half} m, {}: off by {off:e} of {bound:e}, {}",
                ["place", "speed"][c],
                verdict(holds)
            );
        }
    }
    println!(
        "FORMER CUBE: 6 compared, 0 skipped, without the offset worst {former:?} of 1e-12 m and 6e-11 m/s, {}",
        verdict(former[0] <= 1e-12 && former[1] <= 6e-11)
    );
    println!("NEW CUBE: 6 compared, {red} outside");
    assert_eq!(red, 0, "numbers outside their bound");
}

/// A body held together by a pull toward its own middle, 20 cm high and in several layers, that has come to rest presses
/// on the floor with its weight: the mean over 60 steps, after 300. The bound, 1e-3 of the weight, was stated before
/// the first run as what rest means here, a mean upright speed that changes by at most 7.6 mm/s in that second; it is
/// not derived, and no known offset is hidden in it. What the pull gives all particles together, zero up to roundings,
/// is counted.
///
/// This is a sum: it follows from rest and from equal and opposite pushes, so it does not say that the pressure inside
/// is right.
#[test]
fn at_rest_the_floor_carries_the_weight() {
    let weight = 250.0 * config(&USUAL).particle_mass.to_f64() * -USUAL.gravity;
    let mut worst = 0.0_f64;
    for gather in [58.0, 85.0] {
        let mut body = start(&runs()[0], &USUAL);
        let (mut given, mut pulled) = (0.0, 0.0);
        for n in 0..360 {
            let (x, v) = (body.places(), body.speeds());
            let middle = [0, 1, 2].map(|c| x.iter().map(|p| p[c]).sum::<f64>() / 250.0);
            let pull: Vec<V> = x
                .iter()
                .zip(&v)
                .map(|(x, v)| {
                    [gather, 0.55 * gather, gather]
                        .iter()
                        .zip(middle)
                        .zip(x.iter().zip(v))
                        .map(|((gain, m), (x, v))| (v + (m - x) * gain / 60.0).clamp(-4.2, 4.2) - v)
                        .collect::<Vec<f64>>()
                        .try_into()
                        .expect("three axes")
                })
                .collect();
            body.add_speeds(&pull).expect("finite changes");
            step(&mut body);
            if n >= 300 {
                given += body.given()[1];
                pulled +=
                    pull.iter().map(|d| d[1]).sum::<f64>() * config(&USUAL).particle_mass.to_f64();
            }
        }
        let x = body.places();
        let high = x.iter().fold(0.0_f64, |a, p| a.max(p[1]));
        let low = x.iter().filter(|p| p[1] < 0.01).count();
        let off = (given + pulled) / weight - 1.0;
        println!("WEIGHT pull {gather}: the floor gave {given} N s in a second, the pull {pulled:e}, off by {off:e} of the weight, of 1e-3; {high:.3} m high, {low} of 250 on the floor");
        assert!(high > 0.15 && low < 125, "it lies in a layer");
        worst = worst.max(off.abs());
    }
    assert!(worst <= 1e-3);
}

/// The fold of the module `semantics`: the entries by name, each its name's length in 4 bytes big-endian, name, digest
fn fold(entries: &[(&str, [u8; 32])]) -> [u8; 32] {
    let mut sorted = entries.to_vec();
    sorted.sort_unstable_by_key(|(name, _)| *name);
    let mut h = Sha256::new();
    for (name, digest) in sorted {
        h.update(
            u32::try_from(name.len())
                .expect("a short name")
                .to_be_bytes(),
        );
        h.update(name.as_bytes());
        h.update(digest);
    }
    h.finalize().into()
}

fn hex(of: [u8; 32]) -> String {
    of.iter().map(|b| format!("{b:02x}")).collect()
}

/// The bits of the ends of two runs, the same on every target, and the identifier folded from them
#[test]
fn the_ends_have_the_pinned_bits() {
    let mut is = Vec::new();
    for run in runs().into_iter().take(2) {
        let mut body = start(&run, &USUAL);
        for _ in 0..run.steps {
            step(&mut body);
        }
        let mut h = Sha256::new();
        for number in body.places().iter().chain(&body.speeds()).flatten() {
            h.update(number.to_bits().to_le_bytes());
        }
        let digest = h.finalize().into();
        println!("ENDS {} {}", run.name, hex(digest));
        is.push((run.name, digest));
    }
    println!("IDENTIFIER {}", hex(fold(&is)));
    assert_eq!(is.len(), FLUID_F64_PINS.len());
    for ((name, digest), (pin, there)) in is.iter().zip(FLUID_F64_PINS) {
        assert_eq!(
            (*name, hex(*digest)),
            (pin, hex(there)),
            "the bits of an end"
        );
    }
    assert_eq!(hex(fold(&is)), hex(FLUID_F64_SEMANTICS_ID));
}
