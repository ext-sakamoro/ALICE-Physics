//! Periodic axes of the fluid (`FluidConfig::periodic`).
//!
//! Oracles (each states its own reference, none is computed by the code under test):
//!
//! - translation invariance: a simple cubic lattice that fills a box periodic on all
//!   three axes has no edge, so every particle sees the same neighbourhood and every
//!   density is the same number, bit for bit (`Fix128` sums are exact, so the order of
//!   the neighbours does not matter); the value is the lattice sum that
//!   `FluidConfig::lattice_mass` makes `rho_0`, so it is `rho_0` to rounding
//! - Newton 3 across the seam: two overlapping particles on either side of a periodic
//!   face push each other apart with exactly opposite velocities
//! - shift invariance: a block that straddles the seam ends in the same shape, bit for
//!   bit, as the same block placed away from it (positions compared modulo the period)
//! - a uniform stream through the seam stays uniform and inside the period
//! - a period shorter than the kernel radius stands for the same infinite lattice, so the
//!   density is bit-equal to that of the large box (the images of a particle's own copies
//!   are counted, as in the periodic medium)
//! - an empty or reversed range is not a period (`PeriodicAxis::new` gives `None`)
//!
//! Author: Moroya Sakamoto

use alice_physics_core::fluid::{Fluid, FluidConfig, PeriodicAxis};
use alice_physics_core::math::{Fix128, Vec3Fix};

fn f(n: i64, d: i64) -> Fix128 {
    Fix128::from_ratio(n, d)
}

/// Default config without gravity
fn config() -> FluidConfig {
    FluidConfig {
        gravity: Vec3Fix::ZERO,
        ..FluidConfig::default()
    }
}

/// `k` lattice points of spacing `s` per axis, starting half a spacing above `lo`
fn lattice(lo: Fix128, s: Fix128, k: i64) -> Vec<Vec3Fix> {
    let half = s / Fix128::from_int(2);
    let mut out = Vec::new();
    for z in 0..k {
        for y in 0..k {
            for x in 0..k {
                out.push(Vec3Fix::new(
                    lo + half + s * Fix128::from_int(x),
                    lo + half + s * Fix128::from_int(y),
                    lo + half + s * Fix128::from_int(z),
                ));
            }
        }
    }
    out
}

fn axis(lo: Fix128, hi: Fix128) -> Option<PeriodicAxis> {
    Some(PeriodicAxis::new(lo, hi).expect("a non-empty range"))
}

/// The density of a lattice of `k` points per axis that fills a box periodic on all three
/// axes, after one frame (every particle's density, checked to be one value)
fn periodic_lattice_density(k: i64) -> (Fix128, usize) {
    let cfg0 = config();
    let s = cfg0.rest_spacing;
    let lo = f(-2, 5);
    let l = s * Fix128::from_int(k);
    let cfg = FluidConfig {
        periodic: [axis(lo, lo + l); 3],
        ..cfg0
    };
    let mut fluid = Fluid::new(lattice(lo, s, k), cfg);
    fluid
        .step(f(1, 60))
        .expect("no solid of this fluid has walls");
    let first = fluid.densities[0];
    let differing = fluid.densities.iter().filter(|d| **d != first).count();
    (first, differing)
}

/// `x` brought into `[lo, lo + l)`
fn wrap(mut x: Fix128, lo: Fix128, l: Fix128) -> Fix128 {
    while x < lo {
        x = x + l;
    }
    while x >= lo + l {
        x = x - l;
    }
    x
}

#[test]
fn a_lattice_filling_a_fully_periodic_box_has_one_density() {
    let (first, differing) = periodic_lattice_density(8);
    let ratio = (first / config().rest_density).to_f64();
    println!("density / rho_0 = {ratio:.15}, particles with another density: {differing}");
    assert_eq!(differing, 0, "a lattice with no edge must have one density");
    assert!(
        (ratio - 1.0).abs() < 1e-12,
        "the lattice mass makes this lattice rho_0: got {ratio}"
    );
}

#[test]
fn the_same_lattice_without_periodic_axes_has_thinner_faces() {
    // The control of the oracle above: without the periodic images a corner particle sees
    // one octant of its neighbourhood, so the one-density result is the images' doing.
    //
    // Expected value (derived from the kernel, not measured). Poly6 is
    // `W(r) = 315 / (64 pi h^9) (h^2 - r^2)^3`; with `h = 2 s` and a lattice offset `n s`
    // (n an integer vector) the weight is proportional to `(4 - |n|^2)^3` for `|n|^2 < 4`:
    //   |n|^2 = 0: 1 point, weight 64; 1: 6 points, 27; 2: 12 points, 8; 3: 8 points, 1
    // full lattice: 64 + 6 x 27 + 12 x 8 + 8 x 1 = 330
    // corner (the octant with every component >= 0, the particle itself included):
    //   64 + 3 x 27 + 3 x 8 + 1 x 1 = 170
    // `lattice_mass` makes the full sum `rho_0`, so the corner has `rho / rho_0 = 170 / 330
    // = 17 / 33 = 0.515151...` (dimensionless).
    // Conditions the derivation assumes, each set below rather than taken from a default:
    //   substeps 1 and iterations 1: the density is read exactly once, before any
    //     correction moves a particle (with the default 2 substeps the second read sees the
    //     first substep's correction; CI measured 0.515152319, 1.6e-6 from 17/33);
    //   gravity 0: the predicted positions equal the lattice;
    //   XSPH viscosity, cohesion, vorticity confinement and s_corr all 0: they act after
    //     the density read and cannot change it with one substep, but are off so that no
    //     unlisted term is in the step.
    // The value is then exact up to Fix128 rounding (2^-64 relative per operation, a few
    // hundred operations: far below 1e-12).
    let cfg = FluidConfig {
        substeps: 1,
        iterations: 1,
        gravity: Vec3Fix::ZERO,
        viscosity: Fix128::ZERO,
        surface_tension: Fix128::ZERO,
        vorticity_strength: Fix128::ZERO,
        artificial_pressure: Fix128::ZERO,
        ..config()
    };
    let s = cfg.rest_spacing;
    let mut fluid = Fluid::new(lattice(f(-2, 5), s, 8), cfg);
    fluid
        .step(f(1, 60))
        .expect("no solid of this fluid has walls");
    let lo_d = fluid
        .densities
        .iter()
        .copied()
        .fold(fluid.densities[0], |a, b| if b < a { b } else { a });
    let ratio = (lo_d / cfg.rest_density).to_f64();
    let expected = 17.0 / 33.0;
    println!(
        "smallest density / rho_0 without periodic axes = {ratio:.15}, derived {expected:.15}"
    );
    assert!(
        (ratio - expected).abs() < 1e-12,
        "a corner particle sees one octant of the lattice: {ratio}, derived {expected}"
    );
}

#[test]
fn two_particles_across_the_seam_push_each_other_apart_equally() {
    // Two mirrored 3x3 sheets packed across the seam of a periodic x range, compared with
    // the same two sheets in open space (no periodic axis, no boundary): with the images at
    // the right place, the seam is invisible, so every position and velocity must equal the
    // open-space run's translated by its exact Fix128 shift. The reference is the same
    // physics without the seam, so the comparison covers the density solve and the terms
    // after it (XSPH, cohesion, vorticity confinement), which read the images through
    // separate paths.
    //
    // Order of magnitude of the push [own reasoning, not asserted]: each particle has its
    // 8 sheet neighbours and the 9 opposite ones within r <= 0.6 s, i.e. lattice weights
    // (4 - |r/s|^2)^3 of about 50 against 330 for the rest lattice, so rho is about
    // 18 x 55 / 330 = 3 rho_0 and C = rho / rho_0 - 1 is about 2; one correction moves a
    // particle a fraction of the gap s/4 = 0.025 m in a substep of 1/120 s, a speed of order
    // 1 m/s (measured 2.45 m/s). Without the cross-seam pair the sheets have no x force from
    // the solve at all (every particle of a sheet has the same x); the terms after the solve
    // leave 2.3e-5 m/s, which is why `v_a > 0` alone cannot tell the two apart.
    let cfg0 = config();
    let s = cfg0.rest_spacing;
    let h = cfg0.kernel_radius;
    let lo = Fix128::ZERO;
    let l = s * Fix128::from_int(8);
    let cfg = FluidConfig {
        periodic: [axis(lo, lo + l), None, None],
        ..cfg0
    };
    let gap = s / Fix128::from_int(4); // well inside the kernel: C > 0
    let two = Fix128::from_int(2);
    let a_x = lo + gap / two;
    let b_x = lo + l - gap / two;
    // open space: a at x_mid + gap/2, b at x_mid - gap/2, i.e. a moved by x_mid and b by
    // x_mid - l (the image of b that a sees in the periodic run sits at b - l)
    let x_mid = l / two;
    let shift_a = x_mid;
    let shift_b = x_mid - l;
    let sheets = |xa: Fix128, xb: Fix128| {
        // entries alternate a, b
        let mut pos = Vec::new();
        for y in 0..3 {
            for z in 0..3 {
                let dy = s * Fix128::from_int(y) / Fix128::from_int(4);
                let dz = s * Fix128::from_int(z) / Fix128::from_int(4);
                pos.push(Vec3Fix::new(xa, dy, dz));
                pos.push(Vec3Fix::new(xb, dy, dz));
            }
        }
        pos
    };
    let mut fluid = Fluid::new(sheets(a_x, b_x), cfg);
    let mut open = Fluid::new(sheets(a_x + shift_a, b_x + shift_b), cfg0);
    // the open-space run is the seam run without the seam: no periodic axis, no boundary,
    // and every particle more than h from the planes x = lo and x = lo + l
    assert!(open.config.periodic.iter().all(Option::is_none));
    assert!(open.boundary.is_empty() && fluid.boundary.is_empty());
    for p in &open.positions {
        assert!(
            p.x - lo > h && lo + l - p.x > h,
            "open run near a seam plane: {p:?}"
        );
    }
    fluid
        .step(f(1, 60))
        .expect("no solid of this fluid has walls");
    open.step(f(1, 60))
        .expect("no solid of this fluid has walls");

    let mut px = Fix128::ZERO;
    for v in &fluid.velocities {
        px = px + v.x;
    }
    let va = fluid.velocities[0].x;
    let vb = fluid.velocities[1].x;
    let mut compared = 0;
    let mut differing = 0;
    for (k, (p, q)) in fluid.positions.iter().zip(&open.positions).enumerate() {
        let shift = if k % 2 == 0 { shift_a } else { shift_b };
        let back = Vec3Fix::new(q.x - shift, q.y, q.z);
        compared += 1;
        if *p != back || fluid.velocities[k] != open.velocities[k] {
            differing += 1;
        }
    }
    println!(
        "v_a = {:.6e}, v_b = {:.6e}, open-space v_a = {:.6e}, sum p_x = {:?}, compared {compared}, differing {differing}",
        va.to_f64(),
        vb.to_f64(),
        open.velocities[0].x.to_f64(),
        px
    );
    assert_eq!(compared, 18, "every particle is compared");
    assert_eq!(
        differing, 0,
        "across the seam, every particle matches the open-space run bit for bit"
    );
    assert!(
        va > Fix128::ZERO,
        "the sheet just above lo is pushed up: {va:?}"
    );
    let mut unpaired = 0;
    for pair in fluid.velocities.chunks(2) {
        if pair[0].x != -pair[1].x || pair[0].y != pair[1].y || pair[0].z != pair[1].z {
            unpaired += 1;
        }
    }
    assert_eq!(
        unpaired, 0,
        "every mirrored pair moves exactly oppositely in x"
    );
    assert!(px.is_zero(), "total x momentum stays exactly 0: {px:?}");
}

#[test]
fn a_block_across_the_seam_ends_as_the_same_block_away_from_it() {
    let cfg0 = config();
    let s = cfg0.rest_spacing;
    let lo = Fix128::ZERO;
    // 32 s = 3.2 m: half the period (1.6 m) exceeds the 0.858 m travel, so a displacement
    // unwraps uniquely
    let l = s * Fix128::from_int(32);
    let cfg = FluidConfig {
        periodic: [axis(lo, lo + l), None, None],
        ..cfg0
    };
    // a 4x4x4 block, laid out 10 % wide and moving at u = 2 m/s along x, once centred in
    // the period and once shifted by half the period, so it straddles the seam and then
    // travels through it.
    //
    // Precondition (derived): the density correction, XSPH (read from a copy of the
    // velocities, symmetric weight) and cohesion act in antisymmetric pairs, so they leave
    // the mean velocity unchanged; frame damping (0.99) is applied after each frame. Without
    // vorticity confinement the mean x displacement over 30 frames of 1/60 s is therefore
    // u dt sum_{f=0}^{29} 0.99^f = 2 / 60 x (1 - 0.99^30) / 0.01 = 0.867665 m, checked below
    // on a twin run with eps_v = 0 (Fix128 rounding: far below 1e-9 m).
    // Vorticity confinement is the only term outside those pairs. The velocity starts
    // uniform, so the curl and the confinement are exactly 0 at the first frame; what it
    // adds by frame 30 is measured as the difference between the two runs and must stay
    // below the 0.367 m margin that the 0.5 m precondition leaves.
    let wide = s * f(11, 10);
    let block = |x0: Fix128| {
        let mut out = Vec::new();
        for z in 0..4 {
            for y in 0..4 {
                for x in 0..4 {
                    out.push(Vec3Fix::new(
                        wrap(x0 + wide * Fix128::from_int(x), lo, l),
                        wide * Fix128::from_int(y),
                        wide * Fix128::from_int(z),
                    ));
                }
            }
        }
        out
    };
    let x_mid = l / Fix128::from_int(2) - wide * f(3, 2);
    let shift = l / Fix128::from_int(2);
    let u = Vec3Fix::new(Fix128::from_int(2), Fix128::ZERO, Fix128::ZERO);
    let mut away = Fluid::new(block(x_mid), cfg);
    let mut across = Fluid::new(block(x_mid + shift), cfg);
    let mut free = Fluid::new(
        block(x_mid),
        FluidConfig {
            vorticity_strength: Fix128::ZERO,
            ..cfg
        },
    );
    for v in away
        .velocities
        .iter_mut()
        .chain(across.velocities.iter_mut())
        .chain(free.velocities.iter_mut())
    {
        *v = u;
    }
    for _ in 0..30 {
        away.step(f(1, 60))
            .expect("no solid of this fluid has walls");
        across
            .step(f(1, 60))
            .expect("no solid of this fluid has walls");
        free.step(f(1, 60))
            .expect("no solid of this fluid has walls");
    }
    // `away` is periodic too; it may cross the seam late, so unwrap its displacement into
    // (-l/2, l/2] before averaging
    let half_l = l / Fix128::from_int(2);
    let mut moved = Fix128::ZERO;
    let mut differing = 0;
    for (i, (p, q)) in away.positions.iter().zip(&across.positions).enumerate() {
        let start = block(x_mid)[i];
        let mut dx = p.x - start.x;
        if dx < -half_l {
            dx = dx + l;
        }
        moved = moved + dx;
        let expect = wrap(p.x + shift, lo, l);
        if q.x != expect || q.y != p.y || q.z != p.z {
            differing += 1;
        }
    }
    let count = Fix128::from_int(away.positions.len() as i64);
    let mean = moved / count;
    let mut moved_free = Fix128::ZERO;
    for (i, p) in free.positions.iter().enumerate() {
        moved_free = moved_free + (p.x - block(x_mid)[i].x);
    }
    let mean_free = moved_free / count;
    // u dt sum_{f=0}^{29} 0.99^f, summed term by term (no libm)
    let mut expected_free = 0.0f64;
    let mut retained = 1.0f64;
    for _ in 0..30 {
        expected_free += 2.0 / 60.0 * retained;
        retained *= 0.99;
    }
    let confinement = (mean - mean_free).to_f64();
    println!(
        "mean x displacement {:.9} m, without vorticity {:.9} m (derived {expected_free:.9}), added by confinement {confinement:.3e} m, particles that differ: {differing}",
        mean.to_f64(),
        mean_free.to_f64()
    );
    assert!(
        (mean_free.to_f64() - expected_free).abs() < 1e-9,
        "pairwise terms keep the mean: travel {} m, derived {expected_free}",
        mean_free.to_f64()
    );
    assert!(
        confinement.abs() < 0.367,
        "vorticity confinement must stay within the margin the precondition leaves: {confinement}"
    );
    assert!(
        mean >= f(1, 2),
        "the block must travel 0.5 m for the comparison to mean something: {mean:?}"
    );
    assert_eq!(differing, 0, "the seam must be invisible");
}

#[test]
fn a_uniform_stream_through_the_seam_stays_uniform_and_inside_the_period() {
    let cfg0 = config();
    let s = cfg0.rest_spacing;
    let k = 6;
    let lo = Fix128::ZERO;
    let l = s * Fix128::from_int(k);
    let cfg = FluidConfig {
        periodic: [axis(lo, lo + l); 3],
        ..cfg0
    };
    let mut fluid = Fluid::new(lattice(lo, s, k), cfg);
    let u = Fix128::from_int(2); // 2 m/s: the stream crosses the period in 0.3 s
    for v in &mut fluid.velocities {
        *v = Vec3Fix::new(u, Fix128::ZERO, Fix128::ZERO);
    }
    for _ in 0..60 {
        fluid
            .step(f(1, 60))
            .expect("no solid of this fluid has walls");
    }
    let v0 = fluid.velocities[0];
    let d0 = fluid.densities[0];
    let mut outside = 0;
    let mut other_v = 0;
    let mut other_d = 0;
    for (p, (v, d)) in fluid
        .positions
        .iter()
        .zip(fluid.velocities.iter().zip(&fluid.densities))
    {
        for c in [p.x, p.y, p.z] {
            if c < lo || c >= lo + l {
                outside += 1;
            }
        }
        if *v != v0 {
            other_v += 1;
        }
        if *d != d0 {
            other_d += 1;
        }
    }
    println!(
        "after 1 s: v = {:.6} m/s, outside {outside}, other velocity {other_v}, other density {other_d}",
        v0.x.to_f64()
    );
    assert_eq!(outside, 0, "positions are wrapped into the period");
    assert_eq!(
        other_v, 0,
        "a uniform stream has no velocity gradient to act on"
    );
    assert_eq!(other_d, 0, "the lattice keeps one density while it streams");
    assert!(v0.x > Fix128::ONE, "the stream still moves: {:?}", v0.x);
}

#[test]
fn a_period_shorter_than_the_kernel_radius_gives_the_same_lattice_density() {
    // k = 1 is a period of one spacing (s = h / 2), k = 2 a period of h, k = 3 of 1.5 h:
    // each box tiles the same infinite lattice as k = 8, so the density is the same sum
    let (big, _) = periodic_lattice_density(8);
    for k in [1, 2, 3] {
        let (d, differing) = periodic_lattice_density(k);
        println!(
            "k = {k}: density / rho_0 = {:.15}, other densities {differing}",
            (d / config().rest_density).to_f64()
        );
        assert_eq!(differing, 0, "k = {k}: one density");
        assert_eq!(d, big, "k = {k}: the same infinite lattice as k = 8");
    }
}

#[test]
fn an_empty_or_reversed_range_is_not_a_period() {
    assert_eq!(PeriodicAxis::new(Fix128::ONE, Fix128::ONE), None);
    assert_eq!(PeriodicAxis::new(Fix128::ONE, Fix128::ZERO), None);
    let a = PeriodicAxis::new(Fix128::ZERO, Fix128::ONE).expect("a period");
    assert_eq!((a.lo(), a.hi()), (Fix128::ZERO, Fix128::ONE));
}
