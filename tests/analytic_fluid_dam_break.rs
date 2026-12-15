//! Dam break against measured data: SPHERIC benchmark Test 2.
//!
//! # Reference (measured, not computed by this crate)
//!
//! K. M. T. Kleefsman, G. Fekken, A. E. P. Veldman, B. Iwanowski and B. Buchner, "A
//! volume-of-fluid based simulation method for wave impact problems", J. Comput. Phys.
//! 206 (2005) 363-393: the MARIN dam break with a box on the tank floor, published as
//! SPHERIC Test 2 (R. Issa and D. Violeau, "Test-case 2: 3D dambreaking", release 1.1,
//! March 2006), <https://spheric-sph.org/tests/test-02>, archive `SPHERIC_Test2.zip`:
//!
//! - geometry: `test_case_2_v1p1.pdf` p. 4, Fig. 6 (side and top views, metres) and Fig. 7
//!   (the box): tank 3.22 x 1 x 1, water 1.228 long x 1 wide x 0.55 high at the right end,
//!   box 0.161 long x 0.403 wide x 0.161 high, its far side 0.744 from the left wall, 0.295
//!   from each side wall; probe H4 in the reservoir, 2.638 from the left wall (0.496 x 3 +
//!   1.150, Fig. 6 top view), mid-width
//! - water: density 1000 kg/m^3 (p. 7, Table 4)
//! - data: `test_case_2_exp_data.xls` (sha256
//!   `8126f8c8f6effb9e8bfb245a2d098186e9ebee2ef6e75fcb1b3166af17883d8c`), sheet
//!   `Experimental_data`, column `H4 (m)` against `Time (s)`, sampled about every 1 ms;
//!   the points below are the rows nearest to t = 0.25, 0.50, ..., 2.50 s (row number in
//!   the comment), values copied as printed by the spreadsheet. Before 0.25 s the gate is
//!   still opening; after about 2.7 s the wave reflected from the left wall returns to the
//!   reservoir (the H4 record rises again), so the window is 0.25-2.50 s.
//!
//! # Gate
//!
//! The same scene at two resolutions, `s = 0.55 / 11` and `s = 0.55 / 22` (kernel radius
//! `2 s`): at every sample time the fine run's error is not larger than the coarse run's
//! (convergence direction, both printed), and the fine run is within `0.1 x 0.55 m` of the
//! measurement.
//!
//! Predicted direction, written before the run with this probe: from t = 1.5 s on the
//! reservoir drains slowly and the error is set by resolution (wall layer of one spacing,
//! kernel smoothing over `2 s`), so the fine error is expected to be the smaller one; at
//! t = 0.25-0.5 s the experiment's gate lifts over a finite time while the scene releases
//! the water at once, a resolution-independent difference, so those two points are
//! expected to be close to a tie and are the likely place for a failure.
//!
//! # Probe [own]
//!
//! The source does not define the gauge: the test description says only "four vertical
//! height probes" and "vertical water height history at probes H4 and H2" (Issa and
//! Violeau 2006, sections 2.1 and 3.1), with no gauge type, footprint or treatment of spray.
//! The comparison is therefore not gauge-matched. The probe here is the water volume in a
//! vertical cylinder of radius `R` around the H4 line divided by its area: with `N(t)` the
//! fluid particles whose centre is within `R` of the line (horizontally, any height),
//! `H(t) = 0.55 m x N(t) / N(0)`. At t = 0 the cylinder holds whole lattice columns of the
//! initial 0.55 m, so `H(0) = 0.55 m` exactly, and each particle stands for the volume of
//! one lattice column cell over the cylinder's lattice area (the disk holds 50 lattice
//! columns at the coarse spacing and 202 at the fine one, 0.995 and 1.005 of `pi R^2 / s^2`).
//! A single particle anywhere above the line moves `H` by `0.55 m / N(0)` (0.000 220 m
//! coarse, 0.000 054 m fine), unlike the highest-particle probe, which a single thrown
//! particle set (the earlier run read 0.741 m at t = 0.5 s, above the initial 0.55 m).
//!
//! `R = 0.2 m`: 4 spacings at the coarse resolution and 8 at the fine one, so the count
//! is not dominated by the disk edge (the edge holds about `2 pi R / s` = 25 and 50 lattice
//! columns per layer, against 50 and 202 inside); the cylinder stays clear of the walls and
//! the gate by more than two kernel radii (0.38 m to the right wall, 0.45 m to the gate
//! line at 1.992 m, 0.3 m to each side wall, against `2 h` = 0.2 m coarse). A linear tilt
//! of the surface across the disk averages out exactly; the curvature term is of order
//! `H'' R^2 / 8`, small against the band.
//!
//! Wall time per resolution is measured outside the test (the simulation keeps no clock):
//! the runner timestamps each output line, and each resolution prints a first line
//! (`n = .. fluid, .. boundary particles`) and a last line (`n = ..: done`).
//!
//! Author: Moroya Sakamoto

use alice_physics_core::fluid::{Fluid, FluidConfig};
use alice_physics_core::math::{Fix128, Vec3Fix};

/// `(t, H4)` in (s, m) from `test_case_2_exp_data.xls`, column `H4 (m)`
const H4_MEASURED: [(f64, f64); 10] = [
    (0.250_010_095_006_052_4, 0.500_333_333_333_333_3), // row 251
    (0.500_024_079_948_228_3, 0.426_133_333_333_333_36), // row 501
    (0.750_012_245_001_429_7, 0.347_400_000_000_000_04), // row 751
    (1.000_026_229_943_605_6, 0.278_866_666_666_666_65), // row 1001
    (1.250_014_394_996_807, 0.223_066_666_666_666_66),  // row 1251
    (1.500_028_379_938_983_7, 0.181_933_333_333_333_34), // row 1501
    (1.750_042_364_881_159_6, 0.153_066_666_666_666_66), // row 1751
    (2.000_030_529_934_361, 0.129_533_333_333_333_33),  // row 2001
    (2.250_018_694_987_562_5, 0.115_266_666_666_666_67), // row 2251
    (2.500_032_679_929_738_3, 0.103_799_999_999_999_99), // row 2501
];

/// Water depth behind the gate (m)
const DEPTH: f64 = 0.55;

fn fx(v: f64) -> Fix128 {
    Fix128::from_f64(v)
}

/// The planes of the tank faces the water touches, as `scene` builds them: +x wall, floor,
/// -z wall, +z wall. A face's boundary points are the ones beyond its plane on the outward
/// side (its shells; the corner columns belong to both faces that meet there).
fn tank_faces() -> [f64; 4] {
    let (len, width) = (fx(3.22), Fix128::ONE);
    let x0 = -len / Fix128::from_int(2);
    let z0 = -width / Fix128::from_int(2);
    [(x0 + len).to_f64(), 0.0, z0.to_f64(), (z0 + width).to_f64()]
}

/// The gap from the water's outer row at `row` to the nearest boundary point of the face whose
/// plane is `plane` on `axis`, outward in +axis when `up`. Only that face's own points count.
fn face_gap(bd: &[[f64; 3]], axis: usize, plane: f64, row: f64, up: bool) -> f64 {
    bd.iter()
        .map(|q| q[axis])
        .filter(|&v| if up { v > plane } else { v < plane })
        .map(|v| (v - row).abs())
        .fold(f64::MAX, f64::min)
}

/// The scene at `n` particle layers over the water depth: the fluid, its probe position
/// (x, z) and the substep count used
fn scene(n: i64) -> (Fluid, Fix128, Fix128) {
    let s = fx(DEPTH) / Fix128::from_int(n);
    let h = s + s;
    let rho0 = Fix128::from_int(1000);
    let config = FluidConfig {
        kernel_radius: h,
        rest_spacing: s,
        particle_mass: FluidConfig::lattice_mass(rho0, h, s),
        gravity: Vec3Fix::new(Fix128::ZERO, -Fix128::from_ratio(981, 100), Fix128::ZERO),
        // a frame of 1/60 s; substeps grow with the resolution so a particle crosses at
        // most about 0.8 s per substep at the 2 sqrt(g H) front speed
        substeps: (2 * n / 11) as usize,
        ..FluidConfig::default()
    };
    // the tank is centred on the origin in x and z (the neighbour grid is centred there)
    let (len, width, height) = (fx(3.22), Fix128::ONE, Fix128::ONE);
    let x0 = -len / Fix128::from_int(2);
    let z0 = -width / Fix128::from_int(2);
    let half = s / Fix128::from_int(2);
    // rows counted the way the boundary counts its cells (nearest whole number of spacings),
    // so the water meets every wall at the boundary's own lattice
    let count = |extent: Fix128| -> i64 { Fluid::lattice_cells(Fix128::ZERO, extent, s) };

    // the water: a lattice against the right wall and the floor
    let (nx, ny, nz) = (count(fx(1.228)), n, count(width));
    let right = x0 + len;
    let mut positions = Vec::new();
    for k in 0..nz {
        for j in 0..ny {
            for i in 0..nx {
                positions.push(Vec3Fix::new(
                    right - half - s * Fix128::from_int(i),
                    half + s * Fix128::from_int(j),
                    z0 + half + s * Fix128::from_int(k),
                ));
            }
        }
    }

    // the tank (two layers of boundary particles) and the box, filled with them
    let mut boundary = Fluid::box_boundary(
        Vec3Fix::new(x0, Fix128::ZERO, z0),
        Vec3Fix::new(x0 + len, height, z0 + width),
        s,
        2,
    );
    let box_hi_x = x0 + fx(0.744);
    let box_lo_x = box_hi_x - fx(0.161);
    let box_lo_z = z0 + fx(0.295);
    let box_hi_z = z0 + width - fx(0.295);
    let box_hi_y = fx(0.161);
    let mut x = box_lo_x + half;
    while x < box_hi_x {
        let mut y = half;
        while y < box_hi_y {
            let mut z = box_lo_z + half;
            while z < box_hi_z {
                boundary.push(Vec3Fix::new(x, y, z));
                z = z + s;
            }
            y = y + s;
        }
        x = x + s;
    }

    let fluid = Fluid::new(positions, config).with_boundary(boundary);
    (fluid, x0 + fx(2.638), Fix128::ZERO)
}

/// Probe radius around the H4 line (m)
const PROBE_RADIUS: f64 = 0.2;

/// Fluid particles whose centre is within `PROBE_RADIUS` of the vertical line (x, z)
fn column_count(fluid: &Fluid, px: Fix128, pz: Fix128) -> usize {
    let r = fx(PROBE_RADIUS);
    let r_sq = r * r;
    fluid
        .positions
        .iter()
        .filter(|p| {
            let dx = p.x - px;
            let dz = p.z - pz;
            dx * dx + dz * dz <= r_sq
        })
        .count()
}

/// Water height at the probe: `0.55 m x N(t) / N(0)` (see the module doc)
fn probe_height(count: usize, count_at_rest: usize) -> f64 {
    DEPTH * (count as f64 / count_at_rest as f64)
}

/// H4 at the sample times for `n` layers (frames of 1/60 s, 15 frames per 0.25 s)
fn run(n: i64) -> Vec<f64> {
    let (mut fluid, px, pz) = scene(n);
    let dt = Fix128::from_ratio(1, 60);
    println!(
        "n = {n}: {} fluid, {} boundary particles, {} substeps",
        fluid.particle_count(),
        fluid.boundary.len(),
        fluid.config.substeps
    );
    let at_rest = column_count(&fluid, px, pz);
    println!("n = {n}: {at_rest} particles in the probe cylinder at rest");
    let mut out = Vec::new();
    for k in 1..=H4_MEASURED.len() {
        for _ in 0..15 {
            fluid.step(dt).expect("no solid of this fluid has walls");
        }
        let h = probe_height(column_count(&fluid, px, pz), at_rest);
        println!("n = {n}: t = {:.2} s, H4 = {h:.4} m", k as f64 * 0.25);
        out.push(h);
    }
    println!("n = {n}: done");
    out
}

#[test]
fn the_probe_reads_the_initial_depth_and_one_far_particle_moves_it_by_one_share() {
    // the probe's own oracle (no stepping): at rest the cylinder holds whole lattice
    // columns, so H = 0.55 m exactly; one particle placed 10 m above the line changes the
    // reading by exactly one share 0.55 m / N(0), the bound of a single-particle effect
    for (n, columns) in [(11_i64, 50_usize), (22, 202)] {
        let (fluid, px, pz) = scene(n);
        let at_rest = column_count(&fluid, px, pz);
        println!("n = {n}: {at_rest} particles in the probe cylinder");
        assert_eq!(
            at_rest,
            columns * n as usize,
            "whole lattice columns in the cylinder"
        );
        assert!((probe_height(at_rest, at_rest) - DEPTH).abs() <= 1e-15);
        let mut positions = fluid.positions.clone();
        positions.push(Vec3Fix::new(px, Fix128::from_int(10), pz));
        let spray = Fluid::new(positions, fluid.config);
        let moved = probe_height(column_count(&spray, px, pz), at_rest) - DEPTH;
        let share = DEPTH / at_rest as f64;
        println!("n = {n}: one far particle moves H by {moved:.3e} m, one share {share:.3e} m");
        assert!(
            (moved - share).abs() <= 1e-15,
            "one particle moves H by one share: {moved}, share {share}"
        );
    }
}

#[test]
#[ignore = "runtime: two resolutions of a 3D dam break (about 5k and 40k particles), run on the weekly ignored job"]
fn reservoir_height_follows_the_measured_dam_break_and_converges() {
    let coarse = run(11);
    let fine = run(22);
    let mut worse = 0;
    let mut outside = 0;
    for (k, (t, h_exp)) in H4_MEASURED.iter().enumerate() {
        let e_c = coarse[k] - h_exp;
        let e_f = fine[k] - h_exp;
        println!(
            "t = {t:.3} s: measured {h_exp:.4}, coarse {:.4} ({e_c:+.4}), fine {:.4} ({e_f:+.4})",
            coarse[k], fine[k]
        );
        if e_f.abs() > e_c.abs() {
            worse += 1;
        }
        if e_f.abs() > 0.1 * DEPTH {
            outside += 1;
        }
    }
    assert_eq!(
        worse, 0,
        "the fine run must not be further from the data than the coarse run"
    );
    assert_eq!(
        outside, 0,
        "the fine run must stay within 0.1 x 0.55 m of the data"
    );
}

/// Diagnosis of the 2-resolution result (n = 22 further from the data than n = 11 before
/// 1.5 s, with a rise of H between 0.75 s and 1.00 s while the reservoir drains). Not an
/// oracle: it prints, per sample, `H` and the max and mean `rho / rho0` of the fluid in the
/// probe cylinder, and the cylinder's particles by height band.
///
/// Arms (n = 22, otherwise the scene's defaults): `a` as the scene; `b` constraint iterations
/// x 4 (40); `c` substeps x 2 (8, half the time step, already CFL-matched to the spacing in
/// the scene). The densities are the solver's last-iteration values of the last substep.
///
/// Written before the run. H1 (the fine overread and rebound are compression the fixed
/// iteration count does not remove) is confirmed if in `a` the mean `rho / rho0` in the
/// cylinder exceeds 1 by about the relative overread of `H` (0.0447 / 0.50 = 9 % at 0.25 s)
/// and rises with the 0.75 -> 1.00 s rebound, and `b` (or `c`) brings both the excess density
/// and the overread down (H series monotone, mean excess at least halved). H1 is refuted if
/// in `a` the mean `rho / rho0` stays within 1 % of 1 while `H` overreads (the count then
/// changes by flow, not compression), or if neither `b` nor `c` moves `H` by more than the
/// coarse-fine gap at the same sample. `b` alone helping points at the iteration count;
/// `c` alone at the time step; both at the density error per substep.
fn diagnose(arm: &str, iterations: usize, substeps: usize, samples: usize) {
    let n = 22;
    let (mut fluid, px, pz) = scene(n);
    if iterations > 0 {
        fluid.config.iterations = iterations;
    }
    if substeps > 0 {
        fluid.config.substeps = substeps;
    }
    let dt = Fix128::from_ratio(1, 60);
    let rho0 = fluid.config.rest_density.to_f64();
    let r_sq = PROBE_RADIUS * PROBE_RADIUS;
    let at_rest = column_count(&fluid, px, pz);
    println!(
        "arm {arm}: n = {n}, iterations {}, substeps {}, {at_rest} in the cylinder at rest",
        fluid.config.iterations, fluid.config.substeps
    );
    let (pxf, pzf) = (px.to_f64(), pz.to_f64());
    for k in 1..=samples {
        for _ in 0..15 {
            fluid.step(dt).expect("no solid of this fluid has walls");
        }
        let mut count = 0usize;
        let mut sum = 0.0;
        let mut max: f64 = 0.0;
        // bands: below the floor, then 0.1 m bands from 0 to 0.6, then above
        let mut bands = [0usize; 8];
        for (p, d) in fluid.positions.iter().zip(&fluid.densities) {
            let (dx, dz) = (p.x.to_f64() - pxf, p.z.to_f64() - pzf);
            if dx * dx + dz * dz > r_sq {
                continue;
            }
            let ratio = d.to_f64() / rho0;
            count += 1;
            sum += ratio;
            max = max.max(ratio);
            let y = p.y.to_f64();
            let band = if y < 0.0 {
                0
            } else {
                ((y / 0.1) as usize + 1).min(7)
            };
            bands[band] += 1;
        }
        let mean = if count > 0 { sum / count as f64 } else { 0.0 };
        println!(
            "arm {arm}: t = {:.2} s, H4 = {:.4} m, rho/rho0 mean {mean:.4} max {max:.4}, bands {bands:?}",
            k as f64 * 0.25,
            probe_height(count, at_rest)
        );
    }
    println!("arm {arm}: done");
}

#[test]
#[ignore = "runtime: diagnosis arm a, n = 22, tens of minutes"]
fn diagnose_arm_a_scene_defaults() {
    diagnose("a", 0, 0, 6);
}

#[test]
#[ignore = "runtime: diagnosis arm b, n = 22, iterations x 4, about two hours"]
fn diagnose_arm_b_iterations_x4() {
    diagnose("b", 40, 0, 4);
}

#[test]
#[ignore = "runtime: diagnosis arm c, n = 22, substeps x 2, about two hours"]
fn diagnose_arm_c_substeps_x2() {
    diagnose("c", 0, 8, 4);
}

/// The water of the scene meets each wall it touches (+x, floor, -z, +z) one spacing from
/// that wall's first boundary shell: the scene counts its rows the way the boundary counts
/// its cells, so the water's lattice and the boundary's are one lattice at every wall.
/// Before the shared count, the +x wall was 0.6 s (n = 11) and 0.2 s (n = 22) from the
/// water. A row count of what fits would leave +z at 2 s (the 1 m width is a few units
/// short of 20 and 40 spacings).
#[test]
fn the_water_meets_every_wall_one_spacing_from_its_first_shell() {
    for n in [11, 22] {
        let (fluid, _, _) = scene(n);
        let s = fluid.config.rest_spacing.to_f64();
        let fl: Vec<[f64; 3]> = fluid
            .positions
            .iter()
            .map(|p| [p.x.to_f64(), p.y.to_f64(), p.z.to_f64()])
            .collect();
        let bd: Vec<[f64; 3]> = fluid
            .boundary
            .iter()
            .map(|p| [p.x.to_f64(), p.y.to_f64(), p.z.to_f64()])
            .collect();
        assert!(!fl.is_empty() && !bd.is_empty(), "n = {n}: empty scene");
        let ext = |a: usize, hi: bool| {
            fl.iter()
                .map(|p| p[a])
                .fold(if hi { f64::MIN } else { f64::MAX }, |m, v| {
                    if hi {
                        m.max(v)
                    } else {
                        m.min(v)
                    }
                })
        };
        let (right, bottom, lo_z, hi_z) =
            (ext(0, true), ext(1, false), ext(2, false), ext(2, true));
        // each face's own points only (beyond its plane): the other faces' lattices run on
        // from min and can lie between the water and a wall without being that wall
        let [px, fy, mz, pz] = tank_faces();
        let gaps = [
            ("+x", face_gap(&bd, 0, px, right, true)),
            ("floor", face_gap(&bd, 1, fy, bottom, false)),
            ("-z", face_gap(&bd, 2, mz, lo_z, false)),
            ("+z", face_gap(&bd, 2, pz, hi_z, true)),
        ];
        println!(
            "n = {n}: gap/s {:?}",
            gaps.iter().map(|&(f, g)| (f, g / s)).collect::<Vec<_>>()
        );
        // the f64 read of coordinates within 3.3 m: 3 roundings of at most 4.4e-16 m each
        for (face, g) in gaps {
            assert!(
                (g - s).abs() <= 3.6e-15,
                "n = {n}: water to {face} shell {} s, want 1",
                g / s
            );
        }
    }
}

/// Start-up diagnosis at `n` layers. Three things are printed:
///
/// 1. The density of each fluid particle before any step, by region. It is computed here in
///    f64 with the poly6 kernel `315 / (64 pi h^9) (h^2 - r^2)^3` over the fluid and the
///    boundary particles. This is the same kernel the solver uses, but not the solver's
///    code. The regions are taken in this order: right wall (within `h` of the water's
///    right face), floor (`y < h`), side walls (within `h` of either side), surface
///    (within `h` of the top), interior.
/// 2. The gap from the water's outermost layer to the nearest boundary layer on the right
///    wall, the floor and the near side wall, in spacings. A lattice continued across the
///    wall gives exactly 1.
/// 3. For each substep of the first 0.25 s, the largest upward speed, the particle's
///    position and its region at t = 0. Each substep is run as one `step` of `dt / S`
///    with `substeps = 1`.
///
/// Decision, written before the run:
/// - E2 (the start is not at `C = 0`) is confirmed if some region starts with mean
///   `rho/rho0 - 1 > 0.01` and the first substeps' largest upward speeds are in that
///   region. The interior lattice is exactly `rho0` by `lattice_mass`.
/// - E1 alone (a start at `C = 0`, with the kick coming from the correction-to-velocity
///   update) shows every region at or below `1.01`, with the large upward speeds arising
///   later, at the release front.
fn startup(n: i64) {
    let (mut fluid, _, _) = scene(n);
    let h = fluid.config.kernel_radius.to_f64();
    let s = DEPTH / n as f64;
    let m = fluid.config.particle_mass.to_f64();
    let rho0 = fluid.config.rest_density.to_f64();
    let h2 = h * h;
    let k = 315.0 / (64.0 * std::f64::consts::PI * (h2 * h2 * h2 * h2 * h));
    let fl: Vec<[f64; 3]> = fluid
        .positions
        .iter()
        .map(|p| [p.x.to_f64(), p.y.to_f64(), p.z.to_f64()])
        .collect();
    let bd: Vec<[f64; 3]> = fluid
        .boundary
        .iter()
        .map(|p| [p.x.to_f64(), p.y.to_f64(), p.z.to_f64()])
        .collect();
    // cells of side h over every point (fluid first, then boundary)
    let cell = |p: &[f64; 3]| -> (i64, i64, i64) {
        (
            (p[0] / h).floor() as i64,
            (p[1] / h).floor() as i64,
            (p[2] / h).floor() as i64,
        )
    };
    let mut grid: std::collections::BTreeMap<(i64, i64, i64), Vec<usize>> =
        std::collections::BTreeMap::new();
    for (i, p) in fl.iter().chain(bd.iter()).enumerate() {
        grid.entry(cell(p)).or_default().push(i);
    }
    let point = |i: usize| -> [f64; 3] {
        if i < fl.len() {
            fl[i]
        } else {
            bd[i - fl.len()]
        }
    };
    let (mut left, mut right, mut top, mut lo_z, mut hi_z) =
        (f64::MAX, f64::MIN, f64::MIN, f64::MAX, f64::MIN);
    for p in &fl {
        left = left.min(p[0]);
        right = right.max(p[0]);
        top = top.max(p[1]);
        lo_z = lo_z.min(p[2]);
        hi_z = hi_z.max(p[2]);
    }
    // one region per face the water touches (+x wall, floor, -z wall, +z wall), its free
    // faces (the surface and the face towards -x, which no wall touches) and the interior
    let region = |p: &[f64; 3]| -> usize {
        if p[0] > right - h {
            0
        } else if p[1] < h {
            1
        } else if p[2] < lo_z + h {
            2
        } else if p[2] > hi_z - h {
            3
        } else if p[1] > top - h {
            4
        } else if p[0] < left + h {
            5
        } else {
            6
        }
    };
    const NAMES: [&str; 7] = [
        "+x wall",
        "floor",
        "-z wall",
        "+z wall",
        "surface",
        "free -x face",
        "interior",
    ];
    let mut stats = [(0usize, 0.0f64, 0.0f64); 7];
    for p in &fl {
        let (cx, cy, cz) = cell(p);
        let mut rho = 0.0;
        for dx in -1..=1 {
            for dy in -1..=1 {
                for dz in -1..=1 {
                    if let Some(list) = grid.get(&(cx + dx, cy + dy, cz + dz)) {
                        for &j in list {
                            let q = point(j);
                            let d = [p[0] - q[0], p[1] - q[1], p[2] - q[2]];
                            let r2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
                            if r2 < h2 {
                                rho += m * k * (h2 - r2) * (h2 - r2) * (h2 - r2);
                            }
                        }
                    }
                }
            }
        }
        let ratio = rho / rho0;
        let st = &mut stats[region(p)];
        st.0 += 1;
        st.1 += ratio;
        st.2 = st.2.max(ratio);
    }
    println!(
        "startup n = {n}: s = {s}, h = {h}, {} fluid, {} boundary",
        fl.len(),
        bd.len()
    );
    for (name, (count, sum, max)) in NAMES.iter().zip(stats) {
        let mean = if count > 0 { sum / count as f64 } else { 0.0 };
        println!("startup n = {n}: t = 0 {name}: {count} particles, rho/rho0 mean {mean:.4} max {max:.4}");
    }
    // the remainder of each tank side in spacings (lattice_cells: in (-1/2, 1/2])
    let sx = fluid.config.rest_spacing;
    let rem = |len: Fix128| -> f64 {
        let k = Fluid::lattice_cells(Fix128::ZERO, len, sx);
        (len - Fix128::from_int(k) * sx).to_f64() / sx.to_f64()
    };
    println!(
        "startup n = {n}: tank remainder r/s x {:.4}, y {:.4}, z {:.4}",
        rem(fx(3.22)),
        rem(Fix128::ONE),
        rem(Fix128::ONE)
    );
    // the gap from the water's outer row to each face it touches, counting only that face's
    // own points (beyond its plane): the floor's x lattice runs on from min under the water and
    // is not the +x wall
    let bottom = fl.iter().map(|p| p[1]).fold(f64::MAX, f64::min);
    let [px, fy, mz, pz] = tank_faces();
    let (gap_px, gap_floor, gap_mz, gap_pz) = (
        face_gap(&bd, 0, px, right, true),
        face_gap(&bd, 1, fy, bottom, false),
        face_gap(&bd, 2, mz, lo_z, false),
        face_gap(&bd, 2, pz, hi_z, true),
    );
    // a wall point in front of the free face: beyond it in -x by less than h, above the floor
    // and between the two side walls
    let no_wall_within_h = !bd
        .iter()
        .any(|q| q[0] < left && q[0] > left - h && q[1] >= 0.0 && q[2] > lo_z && q[2] < hi_z);
    println!(
        "startup n = {n}: gap/s +x wall {:.4}, floor {:.4}, -z wall {:.4}, +z wall {:.4} (each face's own points; lattice continued = 1); free -x face: {}",
        gap_px / s,
        gap_floor / s,
        gap_mz / s,
        gap_pz / s,
        if no_wall_within_h { "no wall within h" } else { "a wall within h" }
    );
    // the first 0.25 s, one substep per call
    let sub = fluid.config.substeps as i64;
    let dt = Fix128::from_ratio(1, 60 * sub);
    fluid.config.substeps = 1;
    let start_region: Vec<usize> = fl.iter().map(region).collect();
    for k in 1..=(15 * sub) {
        fluid.step(dt).expect("no solid of this fluid has walls");
        let mut best = (f64::MIN, 0usize);
        for (i, v) in fluid.velocities.iter().enumerate() {
            let vy = v.y.to_f64();
            if vy > best.0 {
                best = (vy, i);
            }
        }
        let p = fluid.positions[best.1];
        println!(
            "startup n = {n}: substep {k} (t = {:.4} s): max vy {:.4} m/s at ({:.4}, {:.4}, {:.4}), started in {}",
            k as f64 / (60 * sub) as f64,
            best.0,
            p.x.to_f64(),
            p.y.to_f64(),
            p.z.to_f64(),
            NAMES[start_region[best.1]]
        );
    }
    println!("startup n = {n}: done");
}

#[test]
#[ignore = "runtime: start-up diagnosis at n = 11, minutes"]
fn diagnose_startup_n11() {
    startup(11);
}

#[test]
#[ignore = "runtime: start-up diagnosis at n = 22, tens of minutes"]
fn diagnose_startup_n22() {
    startup(22);
}
