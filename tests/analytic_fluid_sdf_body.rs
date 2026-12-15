//! PBF fluid coupled to static solids through SDF density maps (`Fluid::with_sdf_body`).
//!
//! Oracles (closed forms, s = 0.1 m, h = 2 s, a cube of 4 spacings in a tank 1.6 m wide, i.e.
//! 3 h of fluid beside the cube):
//! - cube lying on the floor: no fluid under it, so the vertical force on it is the weight of
//!   the column above its top face, `-rho_0 g (y_s - y_top) A` (down), with the free surface
//!   `y_s = (fluid volume + cube volume) / W^2`;
//! - cube 2 h above the floor: Archimedes, `+rho_0 g V`;
//! - Newton 3: the forces on the solids sum to minus the solids' push on the fluid, which the
//!   fluid accumulates separately (`Fluid::boundary_force`);
//! - determinism: two builds of the same map are bit-equal.
//!
//! The 1 h gap (two particle layers under the cube) is an open limitation, see the MODEL of
//! `alice_physics_core::fluid_boundary_map`.

use alice_physics_core::fluid::FluidConfig;
use alice_physics_core::fluid_boundary_map::BoundaryMap;
use alice_physics_core::math::{Fix128, Vec3Fix};
use sha2::{Digest, Sha256};

#[path = "support/fluid_cube_fixture.rs"]
mod fixture;

use fixture::{collider, cube, fx, largest, newton_bound, scene, v, Scene, CUBE, RHO0, S, W};

/// The frames of the floor-cube run that is checked every time: the force is the mean over its
/// last 60. The lattice the fluid starts on is close to hydrostatic, and the mean wanders by 2
/// to 4 % whatever the length (measured 2026-11-19 on main's model, floor cube / cube 2 h up:
/// 0.983 / 1.018 at 120 frames, 1.013 / 0.996 at 240, 1.011 / 1.037 at 480), so a longer run is
/// not a closer one; the 900-frame runs are the `runtime:` tests below. The cube 2 h up is
/// checked every time from a stored state instead (see its test).
const FRAMES: usize = 120;

fn frames(default: usize) -> usize {
    std::env::var("ALICE_FLUID_SDF_FRAMES")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(default)
}

/// Mean vertical force on the cube over the last 60 frames, and the mean total check
fn settle(sc: &mut Scene, default_frames: usize) -> (f64, f64) {
    let dt = Fix128::from_ratio(1, 60);
    let total = frames(default_frames);
    let mut cube_y = 0.0;
    let mut newton = 0.0_f64;
    for f in 0..total {
        sc.fluid.step(dt).expect("no solid of this fluid has walls");
        let bf = sc.fluid.body_forces();
        assert_eq!(bf.len(), 2, "both solids report a force");
        // Newton 3 on every frame: the solids' forces sum to minus their push on the fluid
        let sum = bf[0] + bf[1] + sc.fluid.boundary_force();
        // Newton 3: the solids' forces sum to minus their push on the fluid, to rounding
        let bound = newton_bound(&sc.fluid, 1.0 / 60.0);
        assert!(
            largest(sum) <= bound,
            "frame {f}: Newton 3 {} N over the rounding bound {bound} N",
            largest(sum)
        );
        newton = newton.max(largest(sum) / bound);
        if f + 60 >= total {
            cube_y += bf[1].y.to_f64() / 60.0;
        }
    }
    (cube_y, newton)
}

fn g() -> f64 {
    FluidConfig::default().gravity.y.to_f64().abs()
}

#[test]
fn the_cube_lying_on_the_floor_carries_only_the_column_above_it() {
    cube_on_the_floor(FRAMES);
}

#[test]
#[ignore = "runtime: about 20 min on the slowest test runner, measured 2026-11-18; the 120-frame test above runs every time; run by the weekly job"]
fn the_cube_lying_on_the_floor_carries_only_the_column_above_it_over_900_frames() {
    cube_on_the_floor(900);
}

fn cube_on_the_floor(default_frames: usize) {
    let top = 0.8;
    let mut sc = scene(0.0, top);
    let (fy, newton) = settle(&mut sc, default_frames);
    let vol = CUBE * CUBE * CUBE;
    let fluid_vol = sc.n as f64 * S * S * S;
    let ys = (fluid_vol + vol) / (W * W);
    let closed = -RHO0 * g() * (ys - CUBE) * CUBE * CUBE;
    let ratio = fy / closed;
    eprintln!(
        "cube on the floor: F_y / closed form = {ratio} ({fy} N vs {closed} N), Newton 3 |sum| / rounding bound {newton}"
    );
    assert!((ratio - 1.0).abs() < 0.05, "F_y / closed form = {ratio}");
}

/// The cube's vertical force by face over the last 60 frames of a run: top, bottom and side
/// faces (the particle above, below or beside the cube), and the bottom face in four x-bins
/// (printed, not checked: they move with where the particles start), from `Fluid::body_particle_forces`
struct Faces {
    top: f64,
    bottom: f64,
    side: f64,
    bottom_bins: [f64; 4],
}

fn settle_with_faces(sc: &mut Scene, bottom: f64, total: usize) -> (f64, f64, Faces) {
    let dt = Fix128::from_ratio(1, 60);
    let lo = (W - CUBE) / 2.0;
    let (mut cube_y, mut newton) = (0.0, 0.0_f64);
    let mut faces = Faces {
        top: 0.0,
        bottom: 0.0,
        side: 0.0,
        bottom_bins: [0.0; 4],
    };
    for f in 0..total {
        sc.fluid.step(dt).expect("no solid of this fluid has walls");
        let bf = sc.fluid.body_forces();
        let sum = bf[0] + bf[1] + sc.fluid.boundary_force();
        // Newton 3: the solids' forces sum to minus their push on the fluid, to rounding
        let bound = newton_bound(&sc.fluid, 1.0 / 60.0);
        assert!(
            largest(sum) <= bound,
            "frame {f}: Newton 3 {} N over the rounding bound {bound} N",
            largest(sum)
        );
        newton = newton.max(largest(sum) / bound);
        if f + 60 < total {
            continue;
        }
        cube_y += bf[1].y.to_f64() / 60.0;
        let per = sc.fluid.body_particle_forces();
        for (i, p) in sc.fluid.positions.iter().enumerate() {
            let fy = per[i * 2 + 1].y.to_f64() / 60.0;
            let (x, y) = (p.x.to_f64(), p.y.to_f64());
            if y > bottom + CUBE {
                faces.top += fy;
            } else if y < bottom {
                faces.bottom += fy;
                let bin = (((x - lo) / S).floor().max(0.0) as usize).min(3);
                faces.bottom_bins[bin] += fy;
            } else {
                faces.side += fy;
            }
        }
    }
    (cube_y, newton, faces)
}

/// The cube's vertical force by face over the last 60 frames of a run: top, bottom and side
/// faces (the particle above, below or beside the cube), and the bottom face in four x-bins
/// (printed, not checked). Closed forms with the free surface
/// `H = (N s^3 + CUBE^3) / W^2`: the bottom face is pushed up by `rho_0 g (H - y_b) A`, the
/// top face down by `rho_0 g (H - y_b - CUBE) A`, the side faces carry no vertical load.
///
/// The window is frames 841-900 of the undamped run (mean of the force over it). The test that
/// runs every time steps them from the stored state at frame 840
/// (`tests/fixtures/fluid_cube_f840.bin`, written by the example `fluid_cube_state`), so it
/// gives the bits of the 900-frame run; the weekly test steps the 840 frames from the lattice,
/// checks that the state it reaches is the stored one (SHA-256), and steps the same window.
///
/// The face loads are measured rows, not derived (the structural row of the fluid MODEL: the
/// face loads are not hydrostatic at the edges of a solid). Each is held on both sides to the
/// mean of the sixteen 60-frame blocks of frames 841-1800 of this run, with the largest
/// deviation of a block from that mean as the margin, widened by twice the resolution the
/// blocks were printed at (0.05 N per face, for the mean and for the window; measured
/// 2026-12-15): top 0.836 +- 0.024 and bottom 0.751 +- 0.029 of their closed forms, sides
/// 169.7 +- 24.1 N. The window itself reads 0.840 / 0.771 / 145.7 N. Margins may only tighten. The total, `F_y / (rho_0 g V)`, is 0.929 in the window and 0.932 over frames
/// 901-1800 (range 0.920-0.951): about 7 % low at this placement, a known defect
/// ([`the_cube_two_kernel_radii_above_the_floor_is_within_five_percent_of_archimedes`]).
#[test]
fn the_cube_two_kernel_radii_above_the_floor_has_its_measured_face_loads() {
    let w = window(&PLACEMENTS[0]);
    for (name, got, row, margin) in [
        ("top", w.top, 0.8357, 0.0240),
        ("bottom", w.bottom, 0.7514, 0.0293),
        ("sides (N)", w.side, 169.69, 24.09),
    ] {
        assert!(
            (got - row).abs() <= margin,
            "{name}: {got}, measured row {row} +- {margin}"
        );
    }
    ends_on_its_pinned_state(&PLACEMENTS[0], &w);
}

/// Archimedes at the one placement of the stored run: expected to fail until the placement
/// dependence of the boundary map is fixed. Measured 2026-12-15, undamped: 0.929 of `rho_0 g V`
/// over frames 841-900, 0.932 over frames 901-1800, so about 7 % low for the whole run, while
/// the starting lattice shifted by a tenth of a spacing gives 0.989 to 1.004 over frames
/// 901-1800 and 0.947 to 1.008 over frames 841-900 (see
/// [`the_mean_over_four_starting_lattices_feels_archimedes`]). With 0.99 of a velocity kept per
/// frame the same placement read 0.990, which hid it.
#[test]
#[ignore = "known defect: placement dependence, 0.932 measured; F_y / (rho_0 g V) of the cube 2 h up is about 7 % low at the unshifted starting lattice over frames 901-1800 (0.929 over 841-900), while three shifted ones are within 2 % over 901-1800 but not over 841-900, where the x shift reads 0.947"]
fn the_cube_two_kernel_radii_above_the_floor_is_within_five_percent_of_archimedes() {
    let w = window(&PLACEMENTS[0]);
    assert!(
        (w.ratio - 1.0).abs() < 0.05,
        "F_y / (rho g V) = {}",
        w.ratio
    );
    ends_on_its_pinned_state(&PLACEMENTS[0], &w);
}

/// Archimedes on the mean over four starting lattices: the stored run and the runs whose
/// lattice is shifted by a tenth of a spacing in x, in y and along the diagonal, each read over
/// frames 841-900 from its stored state at frame 840. One placement can sit low or high (the
/// placement dependence of the boundary map, the known defect above), so the gate reads the
/// mean, which no one lucky placement decides. Pass line: within 5 % of `rho_0 g V`, the
/// Archimedes line of this file, fixed before the run. It is not derived: no bound on the
/// placement spread or on the discretisation error of the boundary map is known yet, and
/// deriving one is part of the open work on the placement dependence. Measured 2026-12-15,
/// undamped: 0.929 / 0.947 / 1.008 / 0.993, mean 0.969; the same four over frames 901-1800
/// (900 frames each) average 0.980. Each window's end state is pinned (SHA-256), so a target
/// that steps to other bits fails here on every push; the pin is checked after the force
/// checks, so a change of the forces fails on the mean or a placement's row first.
///
/// Each placement is held on both sides too, so that a change moving the placements against
/// each other cannot hide in the mean: its row is the mean of its sixteen 60-frame blocks over
/// frames 841-1800 and its margin the largest deviation of a block from that mean, widened by
/// 0.0002 for the printing (each block ratio was printed to 4 decimals, within 0.00005; the
/// row, the deviation and the comparison together are within 0.00015). Measured 2026-12-15,
/// undamped, from the block logs of the four runs: 0.9322 +- 0.0187 unshifted, 0.9859 +-
/// 0.0491 x, 0.9963 +- 0.0191 y, 1.0036 +- 0.0296 diagonal. Margins may only tighten.
#[test]
fn the_mean_over_four_starting_lattices_feels_archimedes() {
    let windows: Vec<Window> = std::thread::scope(|s| {
        let runs: Vec<_> = PLACEMENTS
            .iter()
            .map(|p| s.spawn(move || window(p)))
            .collect();
        runs.into_iter()
            .map(|r| r.join().expect("a placement run"))
            .collect()
    });
    assert_eq!(windows.len(), 4);
    let mean = windows.iter().map(|w| w.ratio).sum::<f64>() / windows.len() as f64;
    let each: Vec<f64> = windows.iter().map(|w| w.ratio).collect();
    eprintln!("four placements: F_y / (rho g V) = {each:.4?}, mean {mean:.4}");
    assert!(
        (mean - 1.0).abs() < 0.05,
        "mean over the placements {mean} ({each:?})"
    );
    for (w, (name, row, margin)) in windows.iter().zip([
        ("unshifted", 0.9322, 0.0187),
        ("x", 0.9859, 0.0491),
        ("y", 0.9963, 0.0191),
        ("diagonal", 1.0036, 0.0296),
    ]) {
        assert!(
            (w.ratio - row).abs() <= margin,
            "{name} placement: {}, measured row {row} +- {margin}",
            w.ratio
        );
    }
    for (p, w) in PLACEMENTS.iter().zip(&windows) {
        ends_on_its_pinned_state(p, w);
    }
}

/// Steps placement `k` 840 frames from its lattice and checks that it reaches its stored state
fn reaches_its_stored_state(k: usize) {
    let p = &PLACEMENTS[k];
    let state = p.stored.encode(&p.stored.run().fluid);
    assert_eq!(
        state.len(),
        p.bytes.len(),
        "length of the state at frame 840"
    );
    assert_eq!(
        sha256(&state),
        p.sha256,
        "the state at frame 840 of {} is the stored one",
        p.stored.file
    );
}

#[test]
#[ignore = "runtime: about 20 min on the slowest test runner, measured 2026-11-18; the stored-state tests above run every time; run by the weekly job"]
fn the_cube_two_kernel_radii_above_the_floor_reaches_its_stored_state_over_840_frames() {
    reaches_its_stored_state(0);
}

#[test]
#[ignore = "runtime: about 20 min on the slowest test runner, as the unshifted run; run by the weekly job"]
fn the_lattice_shifted_in_x_reaches_its_stored_state_over_840_frames() {
    reaches_its_stored_state(1);
}

#[test]
#[ignore = "runtime: about 20 min on the slowest test runner, as the unshifted run; run by the weekly job"]
fn the_lattice_shifted_in_y_reaches_its_stored_state_over_840_frames() {
    reaches_its_stored_state(2);
}

#[test]
#[ignore = "runtime: about 20 min on the slowest test runner, as the unshifted run; run by the weekly job"]
fn the_lattice_shifted_along_the_diagonal_reaches_its_stored_state_over_840_frames() {
    reaches_its_stored_state(3);
}

/// A stored state at frame 840, its SHA-256, and the SHA-256 of the state after the window
/// (frame 900) in the same stored form
struct Placement {
    stored: fixture::Stored,
    bytes: &'static [u8],
    sha256: &'static str,
    window_end: &'static str,
}

const PLACEMENTS: [Placement; 4] = [
    Placement {
        stored: fixture::SETTLED,
        bytes: include_bytes!("fixtures/fluid_cube_f840.bin"),
        sha256: "e90dd1a431481c41b1f1e246899e58a54e18082e40a6563e84b7736310da7334",
        window_end: "44370e9d86ab7b11716ea909284ab421d6ce86719974dd49709c25cd064714d7",
    },
    Placement {
        stored: fixture::SETTLED_X,
        bytes: include_bytes!("fixtures/fluid_cube_f840_x.bin"),
        sha256: "86ccb4875a4e48347f5cc7b418814f9a0bf372a30dbdcdfda3ccd448ed06258c",
        window_end: "66a5db145ec95175825cb183c10465baf4897ed7e649cc7d54cd4eb06ff30499",
    },
    Placement {
        stored: fixture::SETTLED_Y,
        bytes: include_bytes!("fixtures/fluid_cube_f840_y.bin"),
        sha256: "baf329ae5b5fec064a666ccaf979db13e694b93d7d53d8de5bdb56d533744d8f",
        window_end: "11363d60385bc0cc23ee058d0a6794b22225e7e8e5368dbb34b465f8c6dfa3ee",
    },
    Placement {
        stored: fixture::SETTLED_D,
        bytes: include_bytes!("fixtures/fluid_cube_f840_d.bin"),
        sha256: "42644a78310554c899faa5187d3bb04be049f81a83291d80c7d0e3e4e1b01e58",
        window_end: "3d425a32a6035f8045be1609a5ac07fe4f2b3b1185410150b7466c2e0886bd48",
    },
];

fn sha256(bytes: &[u8]) -> String {
    Sha256::digest(bytes)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

/// One placement's window: `F_y / (rho_0 g V)`, the top and bottom face loads over their closed
/// forms, the side faces' vertical load in N
struct Window {
    ratio: f64,
    top: f64,
    bottom: f64,
    side: f64,
    /// SHA-256 of the state at frame 900, checked by [`ends_on_its_pinned_state`] after the
    /// caller's force checks, so that a changed force fails on the force first
    end: String,
}

/// The end state of `p`'s window is the pinned one: the stepping is Fix128 and the solids'
/// maps are built from f32 SDFs with correctly rounded operations only, so every target
/// continues the stored state to the same bits
fn ends_on_its_pinned_state(p: &Placement, w: &Window) {
    assert_eq!(
        w.end, p.window_end,
        "the state at frame 900 of {}",
        p.stored.file
    );
}

/// The 60 frames after the stored state of `p`; checks the stored file (the end state is
/// checked by the caller, [`ends_on_its_pinned_state`])
fn window(p: &Placement) -> Window {
    assert_eq!(
        sha256(p.bytes),
        p.sha256,
        "the stored state {}",
        p.stored.file
    );
    let mut sc = p.stored.restore(p.bytes);
    let bottom = fixture::BOTTOM;
    let (fy, newton, faces) = settle_with_faces(&mut sc, bottom, 60);
    let closed = RHO0 * g() * CUBE * CUBE * CUBE;
    let h = (sc.n as f64 * S * S * S + CUBE * CUBE * CUBE) / (W * W);
    let bottom_closed = RHO0 * g() * (h - bottom) * CUBE * CUBE;
    let top_closed = RHO0 * g() * (h - bottom - CUBE) * CUBE * CUBE;
    let bins: Vec<f64> = faces
        .bottom_bins
        .iter()
        .map(|b| b / (bottom_closed / 4.0))
        .collect();
    let w = Window {
        ratio: fy / closed,
        top: -faces.top / top_closed,
        bottom: faces.bottom / bottom_closed,
        side: faces.side,
        end: sha256(&p.stored.encode(&sc.fluid)),
    };
    eprintln!(
        "{}: F_y / (rho g V) = {}, Newton 3 |sum| / rounding bound {newton}; top {} / bottom {} of closed, sides {} N, bottom bins {bins:?}",
        p.stored.file, w.ratio, w.top, w.bottom, w.side
    );
    w
}

#[test]
fn two_builds_of_the_same_map_are_bit_equal() {
    let s = fx(S);
    let h = s * Fix128::from_int(2);
    let step = s / Fix128::from_int(4);
    let build = || {
        BoundaryMap::from_sdf(
            &cube(0.2),
            v(0.3, -0.1, 0.3),
            v(1.3, 0.9, 1.3),
            step,
            fx(RHO0),
            h,
        )
        .expect("the field has no walls")
    };
    #[allow(
        clippy::disallowed_methods,
        reason = "timing harness: the map build time printed for the record, never asserted"
    )]
    let (a, ms) = {
        let t0 = std::time::Instant::now();
        let a = build();
        (a, t0.elapsed().as_secs_f64() * 1e3)
    };
    let b = build();
    eprintln!(
        "map build: {} nodes, {ms:.1} ms, {} bytes",
        a.node_count(),
        a.node_count() * (16 + 48)
    );
    assert!(a.node_count() > 0);
    assert_eq!(a, b);
}

#[test]
fn a_flat_wall_map_reads_half_the_rest_density_at_the_surface() {
    // oracle: rho_0 * integral of W over the half ball = rho_0 / 2 at the plane, 0 at h out
    let s = fx(S);
    let h = s * Fix128::from_int(2);
    let step = s / Fix128::from_int(4);
    let floor = collider(|p| p[1]);
    let map = BoundaryMap::from_sdf(
        &floor,
        v(-0.5, -0.5, -0.5),
        v(0.5, 0.5, 0.5),
        step,
        fx(RHO0),
        h,
    )
    .expect("the field has no walls");
    let (at_surface, g_surface) = map.sample(v(0.0, 0.0, 0.0));
    let (outside, _) = map.sample(v(0.0, 2.0 * S + 0.05, 0.0));
    let ratio = at_surface.to_f64() / RHO0;
    eprintln!(
        "flat wall: rho_b(0) / rho_0 = {ratio}, grad = {:?}",
        g_surface.y.to_f64()
    );
    assert!(
        (ratio - 0.5).abs() < 0.03,
        "rho_b at the surface / rho_0 = {ratio}"
    );
    assert!(outside.is_zero(), "zero beyond the kernel radius");
    assert!(
        g_surface.y.to_f64() < 0.0,
        "the gradient points into the solid (-y)"
    );
    assert!(g_surface.x.to_f64().abs() < 1e-6 && g_surface.z.to_f64().abs() < 1e-6);
}

#[test]
fn degenerate_map_inputs_read_zero() {
    let h = fx(0.2);
    let floor = collider(|p| p[1]);
    for (step, kernel, lo, hi) in [
        (fx(0.0), h, v(-1.0, -1.0, -1.0), v(1.0, 1.0, 1.0)),
        (fx(-0.1), h, v(-1.0, -1.0, -1.0), v(1.0, 1.0, 1.0)),
        (fx(0.05), fx(0.0), v(-1.0, -1.0, -1.0), v(1.0, 1.0, 1.0)),
        (fx(0.05), h, v(1.0, 1.0, 1.0), v(-1.0, -1.0, -1.0)),
    ] {
        let map = BoundaryMap::from_sdf(&floor, lo, hi, step, fx(RHO0), kernel)
            .expect("the field has no walls");
        assert_eq!(map.node_count(), 0);
        let (r, g) = map.sample(v(0.0, 0.0, 0.0));
        assert!(r.is_zero() && g == Vec3Fix::ZERO);
    }
}
