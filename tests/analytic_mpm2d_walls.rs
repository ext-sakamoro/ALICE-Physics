//! Closed-form oracles of the walls of the 2D material point method
//! ([`alice_physics_core::mpm2d::Mpm2d::set_walls`]): a signed distance field sampled on the
//! grid's nodes, with Coulomb friction.
//!
//! 1. Parity: a flat frictionless wall along a row of nodes is the ground. The wall rule with
//!    normal `(0, 1)` and `μ = 0` removes the downward velocity of the nodes at or below the
//!    row and nothing else, so the particles are bit for bit those of the `ground` run.
//! 2. Rest: a block set on a flat wall with friction does not drift sideways. The load is
//!    symmetric about the block's middle only up to the rounding, so the bound is the rounding
//!    budget of oracle 2 of `analytic_mpm2d.rs` (per step, per particle, per stencil node, 16
//!    roundings of `2⁻⁶⁴`), as a displacement.
//! 3. Slope, below the friction angle (`tan θ < μ`): the block holds. The wall's nodes are
//!    stopped, so the block is a shear column fixed at its base under `ρ g sin θ`: the static
//!    displacement of its centre of mass along the slope is `ρ g sin θ H² / (3 G)` (the mean of
//!    `u(y) = (ρ g sin θ / G)(H y − y² / 2)`), a load applied at once overshoots to twice that,
//!    and the base holds up to one cell above the wall, so once settled it moves no more than
//!    `2 ρ g sin θ (H + Δx)² / (3 G)`. From the start it may also slip while the wall's nodes
//!    take up its weight: the base is found to the stencil's reach, `1.5 Δx` along the normal,
//!    `1.5 Δx tan θ` along the slope.
//! 4. Slope, above the friction angle: once settled the block accelerates at
//!    `a = g (sin θ − μ cos θ)` (Coulomb), for `μ = 0.5`, `0.25` and `0`. Measured by a second
//!    difference of the travel at three times `h` apart, after the first 0.1 s: a block let go
//!    at once is not rigid (its weight reaches the wall as a wave, and until then little
//!    friction acts; measured, the travel is ahead of the rigid one by a fixed speed of about
//!    0.03 m/s from 0.05 s on), so the travel itself is not compared. Each sample is off the
//!    rigid motion by at most the shear wobble of 3 and `μ` times the same along the normal
//!    (`2 ρ g cos θ (H + Δx)² / (3 M)`, `M = λ + 2 G`), and the second difference sums four.
//! 5. No passage: a block thrown at a wall never has a particle deeper in it than `1.5 Δx`: a
//!    particle that deep has all nine nodes of its stencil inside the wall, and those do not
//!    move inwards. The block leaves the wall again (no adhesion).
//! 6. Invalid walls are refused, and the walls are part of the state: digest, snapshot,
//!    replay.
//! 7. Walls from a field with walls ([`Mpm2d::set_walls_from_sdf`]): the field is read at each
//!    node (reach 0), so it is refused once its clearance is not positive, before the first
//!    node and between two nodes, and the world is unchanged.
#![allow(
    clippy::disallowed_methods,
    reason = "analytic reference: closed forms are evaluated in f64, never by the code under test"
)]

use alice_physics_core::math::Fix128;
use alice_physics_core::mpm2d::{
    ImplicitSolve, Mpm2d, Mpm2dConfig, Mpm2dError, Mpm2dMaterial, Mpm2dModel, V2,
};
use alice_physics_core::sdf_collider::{SdfField, WalledFieldRefusal};
use std::sync::atomic::{AtomicU32, Ordering};

fn fx(v: f64) -> Fix128 {
    Fix128::from_f64(v)
}

const CELL: f64 = 0.01;
const E: f64 = 1.0e5;
const NU: f64 = 0.3;
const RHO: f64 = 1000.0;
const G: f64 = 9.81;
const MU: f64 = 0.5;
/// the block: 8 cells along the wall, 4 cells off it
const W: f64 = 0.08;
const H: f64 = 0.04;
const NODES: usize = 64;

fn shear_modulus() -> f64 {
    E / (2.0 * (1.0 + NU))
}

/// the P-wave modulus `λ + 2 G` in plane strain
fn p_modulus() -> f64 {
    E * (1.0 - NU) / ((1.0 + NU) * (1.0 - 2.0 * NU))
}

fn dt() -> f64 {
    CELL / (E / ((1.0 - NU * NU) * RHO)).sqrt() / 3.0
}

fn world(gravity: [f64; 2], ground: Option<f64>) -> Mpm2d {
    Mpm2d::new(
        Mpm2dConfig {
            origin: [Fix128::ZERO, Fix128::ZERO],
            cell: fx(CELL),
            nodes: [NODES, NODES],
            gravity: [fx(gravity[0]), fx(gravity[1])],
            dt: fx(dt()),
            ground: ground.map(fx),
        },
        Mpm2dMaterial::new(fx(E), fx(NU), fx(RHO), Mpm2dModel::FixedCorotated),
    )
    .expect("valid world")
}

/// 2 × 2 particles per cell over the rectangle with corner `corner`, `W` along the unit
/// vector `t` and `H` along `n`, moving at `v`
fn block(world: &mut Mpm2d, corner: [f64; 2], t: [f64; 2], n: [f64; 2], v: [f64; 2]) {
    let (na, nb) = (
        (W / CELL).round() as usize * 2,
        (H / CELL).round() as usize * 2,
    );
    for i in 0..na {
        for j in 0..nb {
            let (s, h) = ((i as f64 + 0.5) * CELL / 2.0, (j as f64 + 0.5) * CELL / 2.0);
            world.add_particle(
                [
                    fx(corner[0] + s * t[0] + h * n[0]),
                    fx(corner[1] + s * t[1] + h * n[1]),
                ],
                [fx(v[0]), fx(v[1])],
                fx(CELL * CELL / 4.0),
            );
        }
    }
}

/// the half plane through `p0` with outward unit normal `n`: distance and normal at `x`
fn half_plane(p0: [f64; 2], n: [f64; 2]) -> impl Fn(V2) -> (Fix128, V2) {
    let (p, n) = ([fx(p0[0]), fx(p0[1])], [fx(n[0]), fx(n[1])]);
    move |x: V2| ((x[0] - p[0]) * n[0] + (x[1] - p[1]) * n[1], n)
}

fn centre_of_mass(w: &Mpm2d) -> [f64; 2] {
    let m = w.mass().to_f64();
    let mut c = [0.0; 2];
    for p in w.particles() {
        c[0] += p.mass.to_f64() * p.x[0].to_f64();
        c[1] += p.mass.to_f64() * p.x[1].to_f64();
    }
    [c[0] / m, c[1] / m]
}

#[test]
fn a_flat_frictionless_wall_is_the_ground() {
    let row = 0.1;
    let mut ground = world([0.0, -G], Some(row));
    let mut wall = world([0.0, -G], None);
    wall.set_walls(half_plane([0.0, row], [0.0, 1.0]), Fix128::ZERO)
        .expect("valid walls");
    for w in [&mut ground, &mut wall] {
        block(w, [0.2, row + 0.02], [1.0, 0.0], [0.0, 1.0], [0.3, 0.0]);
    }
    for step in 0..600 {
        ground.step().expect("ground step");
        wall.step().expect("wall step");
        assert_eq!(ground.particles(), wall.particles(), "step {step}");
    }
    // the block has landed and is sliding: the rule was exercised
    let lowest = wall
        .particles()
        .iter()
        .map(|p| p.x[1].to_f64())
        .fold(f64::INFINITY, f64::min);
    // (a particle stops within its stencil's reach of the row, 1.5 cells, and the block
    // rebounds from there; free fall would be `g t` by now)
    assert!(
        lowest < row + 2.0 * CELL,
        "the block reached the wall: {lowest}"
    );
    let vy = wall.momentum()[1].to_f64() / wall.mass().to_f64();
    assert!(
        vy > -G * 600.0 * dt() / 2.0,
        "the wall stopped the fall: {vy}"
    );
}

#[test]
fn a_block_rests_on_a_flat_wall_without_drift() {
    let row = 0.1;
    let mut w = world([0.0, -G], None);
    w.set_walls(half_plane([0.0, row], [0.0, 1.0]), fx(MU))
        .expect("valid walls");
    block(&mut w, [0.28, row], [1.0, 0.0], [0.0, 1.0], [0.0, 0.0]);
    let start = centre_of_mass(&w);
    let steps = 2000usize;
    for _ in 0..steps {
        w.step().expect("step");
    }
    let end = centre_of_mass(&w);
    // rounding budget as a displacement: steps² dt per step of velocity error, each step's
    // error 16 roundings per particle per stencil node, scaled by the speed scale g dt
    let per_step = 16.0 * 9.0 * w.particles().len() as f64 * 2f64.powi(-64);
    let budget = per_step * (steps as f64).powi(2) * dt() * (G * dt()).max(1.0);
    assert!(
        (end[0] - start[0]).abs() <= budget,
        "sideways drift {} over the rounding budget {budget}",
        end[0] - start[0]
    );
    // it stands on the wall: within the static compression below the start, doubled for the
    // load applied at once, and one cell for the base
    let sink = 2.0 * RHO * G * (H + CELL).powi(2) / (3.0 * p_modulus()) + CELL;
    assert!(
        start[1] - end[1] <= sink && end[1] <= start[1] + 1e-12,
        "height {end:?}"
    );
}

/// the block on a slope of angle `theta`: the travel of the centre of mass down the slope and
/// along the normal, m, at each of `times` (ascending, s)
fn slope_run(theta: f64, mu: f64, times: &[f64]) -> Vec<(f64, f64)> {
    let (s, c) = theta.sin_cos();
    let (t, n) = ([c, s], [-s, c]);
    let p0 = [0.32, 0.2];
    let mut w = world([0.0, -G], None);
    w.set_walls(half_plane(p0, n), fx(mu)).expect("valid walls");
    // the block's lower edge on the wall, its middle 0.06 m up the slope from `p0`
    let corner = [
        p0[0] + (0.06 - W / 2.0) * t[0],
        p0[1] + (0.06 - W / 2.0) * t[1],
    ];
    block(&mut w, corner, t, n, [0.0, 0.0]);
    let start = centre_of_mass(&w);
    let mut done = 0usize;
    times
        .iter()
        .map(|time| {
            let until = (time / dt()).round() as usize;
            for _ in done..until {
                w.step().expect("step");
            }
            done = until;
            let end = centre_of_mass(&w);
            let d = [end[0] - start[0], end[1] - start[1]];
            (-(d[0] * t[0] + d[1] * t[1]), d[0] * n[0] + d[1] * n[1])
        })
        .collect()
}

/// twice the static travel of the centre of mass of the block as a shear column under
/// `ρ g sin θ`, its base up to a cell off the wall
fn shear_wobble(theta: f64) -> f64 {
    2.0 * RHO * G * theta.sin() * (H + CELL).powi(2) / (3.0 * shear_modulus())
}

/// the same along the normal: the block as a bar under `ρ g cos θ`
fn normal_wobble(theta: f64) -> f64 {
    2.0 * RHO * G * theta.cos() * (H + CELL).powi(2) / (3.0 * p_modulus())
}

/// twice the static shortening of the block between its bottom and top along the normal: a bar
/// of length `L` under its own weight `ρ g cos θ` shortens at its free end by `ρ g cos θ L² / (2 M)`
/// (`M` the P-wave modulus), doubled for the load applied at once; `L` is taken as `H + Δx` (the
/// base found up to a cell off the wall, as in `normal_wobble`, which is the same bar's centre
/// of mass, `L² / 3` in place of `L² / 2`)
fn height_wobble(theta: f64) -> f64 {
    RHO * G * theta.cos() * (H + CELL).powi(2) / p_modulus()
}

/// The block on a slope of angle `theta` over `until` s: the largest change of its height (the
/// mean of the top row minus the mean of the bottom row, along the normal) and the lowest travel
/// of the bottom row's mean along the normal (negative toward the wall), m.
fn slope_contact(theta: f64, mu: f64, until: f64) -> (f64, f64) {
    let (s, c) = theta.sin_cos();
    let (t, n) = ([c, s], [-s, c]);
    let p0 = [0.32, 0.2];
    let mut w = world([0.0, -G], None);
    w.set_walls(half_plane(p0, n), fx(mu)).expect("valid walls");
    let corner = [
        p0[0] + (0.06 - W / 2.0) * t[0],
        p0[1] + (0.06 - W / 2.0) * t[1],
    ];
    block(&mut w, corner, t, n, [0.0, 0.0]);
    let (na, nb) = (
        (W / CELL).round() as usize * 2,
        (H / CELL).round() as usize * 2,
    );
    let rows = |w: &Mpm2d| {
        let along_n = |k: usize| {
            let x = w.particles()[k].x;
            (x[0].to_f64() - p0[0]) * n[0] + (x[1].to_f64() - p0[1]) * n[1]
        };
        let bottom = (0..na).map(|i| along_n(i * nb)).sum::<f64>() / na as f64;
        let top = (0..na).map(|i| along_n(i * nb + nb - 1)).sum::<f64>() / na as f64;
        (bottom, top - bottom)
    };
    let (bottom0, height0) = rows(&w);
    let (mut squeeze, mut sink) = (0.0f64, 0.0f64);
    for _ in 0..(until / dt()).round() as usize {
        w.step().expect("step");
        let (bottom, height) = rows(&w);
        squeeze = squeeze.max((height - height0).abs());
        sink = sink.min(bottom - bottom0);
    }
    (squeeze, sink)
}

/// Along the normal, the block on a slope keeps to two derived bounds over 0.2 s: its height
/// changes by at most `height_wobble` (twice the static shortening of the block under
/// `ρ g cos θ`, the load applied at once), and its bottom row sinks by at most `Δx / 4`, the row's
/// starting height above the face (a particle's centre does not pass a flat face the grid's
/// nodes lie along). The bottom row's rise is not bounded here: under friction the block tilts
/// and the rest height is not unique (`a_thrown_block_comes_to_rest_level`, a known defect).
fn assert_slope_contact(theta: f64, mu: f64) {
    let (squeeze, sink) = slope_contact(theta, mu, 0.2);
    assert!(
        squeeze <= height_wobble(theta),
        "θ {theta} μ {mu}: the block's height changed by {squeeze} m, over {}",
        height_wobble(theta)
    );
    assert!(
        sink >= -CELL / 4.0,
        "θ {theta} μ {mu}: the bottom row sank {sink} m, past the face at {}",
        -CELL / 4.0
    );
}

/// the acceleration down the slope from three samples `h` apart (a second difference), and
/// what the block's wobble can add to it: each sample is off the rigid travel by at most the
/// shear wobble and `mu` times the normal wobble, and the second difference sums four of them
fn settled_acceleration(theta: f64, mu: f64) -> (f64, f64) {
    let h = 0.05;
    let s = slope_run(theta, mu, &[0.1, 0.1 + h, 0.1 + 2.0 * h]);
    let a = (s[2].0 - 2.0 * s[1].0 + s[0].0) / (h * h);
    (
        a,
        4.0 * (shear_wobble(theta) + mu * normal_wobble(theta)) / (h * h),
    )
}

#[test]
fn a_block_below_the_friction_angle_holds() {
    let theta = 20f64.to_radians();
    assert!(theta.tan() < MU);
    let s = slope_run(theta, MU, &[0.2, 0.4]);
    // settled: it does not creep
    let creep = s[1].0 - s[0].0;
    assert!(
        creep.abs() <= shear_wobble(theta),
        "crept {creep} m in 0.2 s, the shear column allows {}",
        shear_wobble(theta)
    );
    // from the start: the shear column, and the base found to the stencil's reach (1.5 cells
    // along the normal, so `1.5 Δx tan θ` along the slope before the wall's nodes carry it)
    let whole = shear_wobble(theta) + 1.5 * CELL * theta.tan();
    assert!(s[1].0.abs() <= whole, "moved {} m, allowed {whole}", s[1].0);
    assert_slope_contact(theta, MU);
}

#[test]
fn a_block_above_the_friction_angle_slides_by_coulomb() {
    let theta = 33f64.to_radians();
    assert!(theta.tan() > MU);
    let expected = G * (theta.sin() - MU * theta.cos());
    let (a, bound) = settled_acceleration(theta, MU);
    assert!(
        (a - expected).abs() <= bound,
        "accelerates at {a} m/s², Coulomb gives {expected} ± {bound}"
    );
    // friction matters in this scene: `g sin θ` is further than the bound
    assert!(
        G * theta.sin() - expected > 2.0 * bound,
        "the scene separates μ from no friction"
    );
    assert_slope_contact(theta, MU);
}

#[test]
fn friction_is_read_from_the_walls() {
    // the same slope with no friction, and with half of it
    let theta = 33f64.to_radians();
    for mu in [0.0, MU / 2.0] {
        let expected = G * (theta.sin() - mu * theta.cos());
        let (a, bound) = settled_acceleration(theta, mu);
        assert!(
            (a - expected).abs() <= bound,
            "μ {mu}: accelerates at {a} m/s², Coulomb gives {expected} ± {bound}"
        );
        assert_slope_contact(theta, mu);
    }
}

#[test]
fn no_particle_passes_a_wall_and_the_block_leaves_it() {
    // a wall on the right at x = 0.4, the block thrown at it at 1 m/s (the bar wave is
    // 10.5 m/s), no gravity
    let (at, speed) = (0.4, 1.0);
    let mut w = world([0.0, 0.0], None);
    w.set_walls(half_plane([at, 0.0], [-1.0, 0.0]), fx(MU))
        .expect("valid walls");
    block(
        &mut w,
        [at - 0.05 - H, 0.28],
        [0.0, 1.0],
        [1.0, 0.0],
        [speed, 0.0],
    );
    let mut deepest = f64::INFINITY;
    let mut touched = false;
    for _ in 0..(0.3 / dt()).round() as usize {
        w.step().expect("step");
        for p in w.particles() {
            let d = at - p.x[0].to_f64();
            deepest = deepest.min(d);
            touched |= d < CELL;
        }
    }
    assert!(touched, "the block reached the wall");
    assert!(
        deepest >= -1.5 * CELL,
        "a particle went {deepest} m into the wall"
    );
    let v = w.momentum()[0].to_f64() / w.mass().to_f64();
    assert!(v < 0.0, "the block left the wall: normal speed {v}");
    assert!(v.abs() <= speed, "it left no faster than it came: {v}");
}

#[test]
fn invalid_walls_are_refused_and_change_nothing() {
    let mut w = world([0.0, -G], None);
    block(&mut w, [0.28, 0.2], [1.0, 0.0], [0.0, 1.0], [0.0, 0.0]);
    let before = w.clone();
    let flat = half_plane([0.0, 0.1], [0.0, 1.0]);
    assert_eq!(
        w.set_walls(&flat, fx(-0.1)),
        Err(Mpm2dError::Invalid("walls: friction"))
    );
    assert_eq!(
        w.set_walls(
            |_x: V2| (Fix128::ZERO, [Fix128::ZERO, Fix128::ZERO]),
            fx(MU)
        ),
        Err(Mpm2dError::Invalid("walls: normal"))
    );
    assert_eq!(w, before);
    // a normal of any length is taken as a direction
    let mut long = w.clone();
    long.set_walls(|x: V2| (x[1] - fx(0.1), [Fix128::ZERO, fx(3.0)]), fx(MU))
        .expect("valid walls");
    w.set_walls(&flat, fx(MU)).expect("valid walls");
    assert_eq!(w, long);
    // the backward Euler step does not know the walls: refused, nothing changed
    let held = w.clone();
    assert_eq!(
        w.step_implicit(&ImplicitSolve::default()).map(|_| ()),
        Err(Mpm2dError::Invalid("implicit: walls"))
    );
    assert_eq!(w, held);
    w.clear_walls();
    assert_eq!(w, before);
}

#[test]
fn the_walls_are_part_of_the_state() {
    let build = |mu: f64| {
        let mut w = world([0.0, -G], None);
        w.set_walls(half_plane([0.0, 0.1], [0.0, 1.0]), fx(mu))
            .expect("valid walls");
        block(&mut w, [0.28, 0.1], [1.0, 0.0], [0.0, 1.0], [0.4, 0.0]);
        w
    };
    let (mut a, mut b, other) = (build(MU), build(MU), build(0.25));
    assert_ne!(a.state_digest(), other.state_digest(), "μ is in the digest");
    let mut bare = a.clone();
    bare.clear_walls();
    assert_ne!(
        a.state_digest(),
        bare.state_digest(),
        "the walls are in the digest"
    );
    for _ in 0..200 {
        a.step().expect("step");
        b.step().expect("step");
    }
    assert_eq!(a.state_digest(), b.state_digest());
    let mut back = Mpm2d::restore(&a.snapshot()).expect("restores");
    assert_eq!(back, a);
    for _ in 0..200 {
        a.step().expect("step");
        back.step().expect("step");
    }
    assert_eq!(a.state_digest(), back.state_digest());
    // a world without walls keeps the first layout: version 1, byte for byte
    assert_eq!(bare.snapshot()[4..6], 1u16.to_le_bytes());
    assert_eq!(
        a.snapshot()[4..6],
        Mpm2d::SNAPSHOT_VERSION_WALLS.to_le_bytes()
    );
    assert_eq!(
        Mpm2d::SNAPSHOT_VERSION_WALLS,
        5,
        "the walls' layout with node distances"
    );
    // a snapshot of the walls' layout before node distances (version 2) is refused by name
    let mut old = a.snapshot();
    old[4..6].copy_from_slice(&2u16.to_le_bytes());
    assert_eq!(
        Mpm2d::restore(&old),
        Err(Mpm2dError::SnapshotVersion {
            found: 2,
            readable: &Mpm2d::SNAPSHOT_READABLE
        })
    );
}

/// The floor `y = 0.1` with walls `1/2` from it, whose clearance drops to 0 once its distance
/// has been read `after` times (never when `after` is 0): a field that changes while the walls
/// are sampled from it.
struct Lowering {
    reads: AtomicU32,
    after: u32,
    clearance: AtomicU32,
}

impl Lowering {
    fn new(after: u32, clearance: f32) -> Self {
        Self {
            reads: AtomicU32::new(0),
            after,
            clearance: AtomicU32::new(clearance.to_bits()),
        }
    }
}

impl SdfField for Lowering {
    fn distance(&self, _x: f32, y: f32, _z: f32) -> f32 {
        let n = self.reads.fetch_add(1, Ordering::SeqCst) + 1;
        if self.after != 0 && n >= self.after {
            self.clearance.store(0.0_f32.to_bits(), Ordering::SeqCst);
        }
        y - 0.1
    }
    fn normal(&self, _x: f32, _y: f32, _z: f32) -> (f32, f32, f32) {
        (0.0, 1.0, 0.0)
    }
    fn wall_clearance(&self) -> f32 {
        f32::from_bits(self.clearance.load(Ordering::SeqCst))
    }
}

/// oracle 7: the contract of `WalledFieldRefusal::NoClearance` for a read at reach 0. A field
/// with walls and a positive clearance gives the walls of the same field without walls (bit for
/// bit, digest); a clearance of 0 is refused before any node is read; a clearance that drops to 0 after
/// the 10th read (of `64 × 64` nodes) is refused at the next node, after 10 reads and not
/// more, and the world is what it was.
#[test]
fn walls_from_a_field_with_walls_are_refused_without_clearance() {
    let no_clearance = Err(Mpm2dError::WalledField(WalledFieldRefusal::NoClearance {
        clearance: 0.0,
    }));
    let mut w = world([0.0, -G], None);
    block(&mut w, [0.28, 0.2], [1.0, 0.0], [0.0, 1.0], [0.0, 0.0]);
    let before = w.clone();
    // the same floor without walls (clearance +∞)
    let mut flat = w.clone();
    flat.set_walls_from_sdf(&Lowering::new(0, f32::INFINITY), fx(MU))
        .expect("a field without walls is read");
    assert_ne!(flat, w, "the floor is in the world");
    // a positive clearance: the floor, read at every node
    let open = Lowering::new(0, 0.5);
    let mut from_field = w.clone();
    from_field
        .set_walls_from_sdf(&open, fx(MU))
        .expect("a positive clearance is read at reach 0");
    assert_eq!(open.reads.load(Ordering::SeqCst) as usize, NODES * NODES);
    assert_eq!(from_field.state_digest(), flat.state_digest());
    // no clearance from the start: nothing read
    let shut = Lowering::new(0, 0.0);
    assert_eq!(w.set_walls_from_sdf(&shut, fx(MU)), no_clearance);
    assert_eq!(
        shut.reads.load(Ordering::SeqCst),
        0,
        "refused before any read"
    );
    assert_eq!(w, before);
    // the clearance drops to 0 at the 10th read: the 11th node is refused
    let lowering = Lowering::new(10, 0.5);
    assert_eq!(w.set_walls_from_sdf(&lowering, fx(MU)), no_clearance);
    assert_eq!(
        lowering.reads.load(Ordering::SeqCst),
        10,
        "no read after the drop"
    );
    assert_eq!(w, before);
    // walls already set are kept when the new ones are refused
    let mut kept = flat.clone();
    assert_eq!(
        kept.set_walls_from_sdf(&Lowering::new(10, 0.5), fx(0.25)),
        no_clearance
    );
    assert_eq!(kept, flat);
}

/// oracle 8: the entry check comes before the other refusals of the call. A friction that is
/// not finite or negative is refused by `set_walls` before it reads any node, so a field with
/// no clearance given with such a friction is refused for its walls (the entry check), not for
/// the friction; the same friction with a field without walls is refused for the friction.
#[test]
fn walls_with_no_clearance_are_refused_before_a_bad_friction() {
    let mut w = world([0.0, -G], None);
    let before = w.clone();
    let shut = Lowering::new(0, 0.0);
    assert_eq!(
        w.set_walls_from_sdf(&shut, fx(-1.0)),
        Err(Mpm2dError::WalledField(WalledFieldRefusal::NoClearance {
            clearance: 0.0
        }))
    );
    assert_eq!(
        shut.reads.load(Ordering::SeqCst),
        0,
        "refused before any read"
    );
    assert_eq!(w, before);
    assert_eq!(
        w.set_walls_from_sdf(&Lowering::new(0, f32::INFINITY), fx(-1.0)),
        Err(Mpm2dError::Invalid("walls: friction")),
        "without walls the friction is what is refused"
    );
}

/// Measurement (not an oracle): the slope runs sampled in time.
/// A block thrown along a flat wall with friction comes to rest level: the bottom row's rear and
/// front stand at the same height within `normal_wobble(0)`, twice the static compression of
/// the block under its weight (the tolerance a resting elastic block can carry as a difference
/// along its base; friction only tilts it while it decelerates). Today the rest height is not
/// unique: the wall holds a node row at zero normal speed, so a bottom particle anywhere from 0
/// to 0.5 Δx above that row is held there (the quadratic stencil gives the row the weight
/// `3/4 − (h/Δx)²`), and the tilt the deceleration gives stays.
#[test]
#[ignore = "known defect: AUD-A-S6W1-014: the rest height on a wall is not unique (a band of 0.5 Δx above the top in-wall node row); a block thrown at 0.5 m/s along a flat wall with μ 0.5 rests with its rear 0.887 mm above its front (0.89 to 1.3 mm on the slopes), against a tolerance of 0.121 mm; the fix changes the contact rule and is planned for the next major version"]
fn a_thrown_block_comes_to_rest_level() {
    let p0 = [0.32, 0.2];
    let mut w = world([0.0, -G], None);
    w.set_walls(half_plane(p0, [0.0, 1.0]), fx(MU))
        .expect("valid walls");
    let corner = [p0[0] + 0.06 - W / 2.0, p0[1]];
    block(&mut w, corner, [1.0, 0.0], [0.0, 1.0], [-0.5, 0.0]);
    for _ in 0..(0.4 / dt()).round() as usize {
        w.step().expect("step");
    }
    let nb = (H / CELL).round() as usize * 2;
    let na = (W / CELL).round() as usize * 2;
    let height = |i: usize| w.particles()[i * nb].x[1].to_f64() - p0[1];
    let speed = w
        .particles()
        .iter()
        .map(|p| p.v[0].to_f64().hypot(p.v[1].to_f64()))
        .fold(0.0f64, f64::max);
    assert!(speed < 0.01, "the block is still moving at {speed} m/s");
    let tilt = height(na - 1) - height(0);
    assert!(
        tilt.abs() <= normal_wobble(0.0),
        "the block rests tilted: rear {} m above front, the tolerance is {}",
        tilt,
        normal_wobble(0.0)
    );
}

/// The block on a 20° slope with `μ = 0.5` at the given cell size, its bottom row `lift` above the
/// face at the start, its weight raised evenly from 0 over 0.2 s and then held: the travel of
/// its centre of mass down the slope at 0.25 s and at 0.5 s, m. The weight is a load on every
/// particle, since a world's gravity is fixed.
fn travel_under_a_slow_load(cell: f64, lift: f64) -> (f64, f64) {
    let (s, c) = 20f64.to_radians().sin_cos();
    let (t, n, p0) = ([c, s], [-s, c], [0.5, 0.42]);
    let dt = cell / (E / ((1.0 - NU * NU) * RHO)).sqrt() / 3.0;
    let nodes = (NODES as f64 * CELL / cell).round() as usize;
    let mut w = Mpm2d::new(
        Mpm2dConfig {
            origin: [Fix128::ZERO, Fix128::ZERO],
            cell: fx(cell),
            nodes: [nodes, nodes],
            gravity: [Fix128::ZERO, Fix128::ZERO],
            dt: fx(dt),
            ground: None,
        },
        Mpm2dMaterial::new(fx(E), fx(NU), fx(RHO), Mpm2dModel::FixedCorotated),
    )
    .expect("valid world");
    w.set_walls(half_plane(p0, n), fx(MU)).expect("valid walls");
    let (na, nb) = (
        (W / cell).round() as usize * 2,
        (H / cell).round() as usize * 2,
    );
    for i in 0..na {
        for j in 0..nb {
            let (a, h) = (
                0.02 + (i as f64 + 0.5) * cell / 2.0,
                lift + j as f64 * cell / 2.0,
            );
            w.add_particle(
                [
                    fx(p0[0] + a * t[0] + h * n[0]),
                    fx(p0[1] + a * t[1] + h * n[1]),
                ],
                [Fix128::ZERO, Fix128::ZERO],
                fx(cell * cell / 4.0),
            );
        }
    }
    let start = centre_of_mass(&w);
    let mut run = |from: f64, to: f64| {
        for k in (from / dt).round() as usize..(to / dt).round() as usize {
            let g = fx(G * ((k + 1) as f64 * dt / 0.2).min(1.0));
            let loads: Vec<(usize, V2)> = w
                .particles()
                .iter()
                .enumerate()
                .map(|(i, p)| (i, [Fix128::ZERO, -(p.mass * g)]))
                .collect();
            w.step_with_loads(&loads).expect("step");
        }
        let end = centre_of_mass(&w);
        -((end[0] - start[0]) * t[0] + (end[1] - start[1]) * t[1])
    };
    let settled = run(0.0, 0.25);
    (settled, run(0.25, 0.5))
}

/// A block loaded slowly holds on a slope below the friction angle (`tan θ < μ`, rigid statics:
/// the friction the weight asks for is `tan θ / μ = 0.73` of what Coulomb allows), at `Δx` and
/// at `Δx / 2`, started a quarter cell above the face and on it. Two limits: after the load is
/// steady it does not creep by more than the static shear travel of the block's centre of mass,
/// `ρ g sin θ L² / (3 G)` with `L = H + Δx` (half of `shear_wobble`, which is for a load applied
/// at once); and from the start it stays within `a_block_below_the_friction_angle_holds`'s limit.
/// The slow load is part of the claim: statics says nothing about a load applied at once to a
/// body with no damping, and at `Δx / 2` such a block slides (the CHANGELOG gives the numbers).
#[test]
fn a_slowly_loaded_block_holds_on_a_slope_at_both_cell_sizes() {
    let theta = 20f64.to_radians();
    assert!(theta.tan() < MU);
    for cell in [CELL, CELL / 2.0] {
        let shear = RHO * G * theta.sin() * (H + cell).powi(2) / (3.0 * shear_modulus());
        let whole = 2.0 * shear + 1.5 * cell * theta.tan();
        for lift in [cell / 4.0, 0.0] {
            let (settled, end) = travel_under_a_slow_load(cell, lift);
            println!("Δx {cell}, start {lift}: {settled:e} m at 0.25 s, {end:e} m at 0.5 s, creep limit {shear:e}, whole {whole:e}");
            assert!(
                (end - settled).abs() <= shear,
                "Δx {cell}, start {lift}: crept {} m in 0.25 s, the static shear travel is {shear}",
                end - settled
            );
            assert!(
                end.abs() <= whole,
                "Δx {cell}, start {lift}: moved {end} m, allowed {whole}"
            );
        }
    }
}

/// The wall rule is continuous in the field's distance at the nodes: two worlds that differ only
/// in walls whose field is moved by `±e` (`e` = 1e-7 m, 1e-5 cell) step once from the same stored
/// state to velocities within `2 (1 + μ) e / dt` of each other and positions within `dt` times
/// that, plus the rounding of one step (a few `Fix128` ulps, taken as 1e-24). Derivation: the
/// rule's bound `−max(d, 0)/dt` moves by at most `e/dt` per world at every node, the removed part
/// and so Coulomb's cut by at most `(1 + μ)` times that, a particle's velocity is the grid's
/// weighted by weights that sum to 1, and its position moves by `dt` times its velocity. The
/// stored state is a block pressed into the corner of two walls, so nodes near the walls are
/// clipped; no node lies within `2e` of the shell's edge (checked), where a normal would appear.
#[test]
fn the_wall_rule_moves_by_the_field_change_in_one_step() {
    let e = 1.0e-7;
    let corner = |off: f64| {
        let c = fx(0.1 + off);
        move |x: V2| {
            let (dx, dy) = (x[0] - c, x[1] - c);
            if dx >= Fix128::ZERO && dy >= Fix128::ZERO {
                if dx < dy {
                    (dx, [Fix128::ONE, Fix128::ZERO])
                } else {
                    (dy, [Fix128::ZERO, Fix128::ONE])
                }
            } else if dx < Fix128::ZERO && dy < Fix128::ZERO {
                let r = (dx * dx + dy * dy).sqrt();
                if r == Fix128::ZERO {
                    // a node a rounding off the corner point: the diagonal out of the corner
                    (Fix128::ZERO, [Fix128::ONE, Fix128::ONE])
                } else {
                    (-r, [-dx / r, -dy / r])
                }
            } else if dx < Fix128::ZERO {
                (dx, [Fix128::ONE, Fix128::ZERO])
            } else {
                (dy, [Fix128::ZERO, Fix128::ONE])
            }
        }
    };
    // no node within 2e of the shell's edge (1.5 cells) in the corner's field
    let field = corner(0.0);
    let mut nearest = f64::INFINITY;
    for i in 0..NODES {
        for j in 0..NODES {
            let x = [fx(i as f64 * CELL), fx(j as f64 * CELL)];
            nearest = nearest.min((field(x).0.to_f64() - 1.5 * CELL).abs());
        }
    }
    assert!(
        nearest > 2.0 * e,
        "a node {nearest} m from the shell's edge"
    );
    let mut w = world([0.0, -G], None);
    w.set_walls(corner(0.0), fx(MU)).expect("valid walls");
    block(&mut w, [0.13, 0.13], [1.0, 0.0], [0.0, 1.0], [-1.0, -1.0]);
    for _ in 0..60 {
        w.step().expect("step");
    }
    let stored = w.snapshot();
    let mut runs = Vec::new();
    for off in [-e, e] {
        let mut v = Mpm2d::restore(&stored).expect("restores");
        v.set_walls(corner(off), fx(MU)).expect("valid walls");
        v.step().expect("step");
        runs.push(v);
    }
    let bound_v = 2.0 * (1.0 + MU) * e / dt() + 1e-24;
    let bound_x = dt() * bound_v + 1e-24;
    let (mut dv, mut dx) = (0.0f64, 0.0f64);
    for (a, b) in runs[0].particles().iter().zip(runs[1].particles()) {
        for k in 0..2 {
            dv = dv.max((a.v[k] - b.v[k]).to_f64().abs());
            dx = dx.max((a.x[k] - b.x[k]).to_f64().abs());
        }
    }
    println!("one step, field ±{e}: velocity {dv:e} (bound {bound_v:e}), position {dx:e} (bound {bound_x:e})");
    assert!(
        dv > 0.0,
        "the two worlds stepped alike: the walls did not act on the block"
    );
    assert!(dv <= bound_v, "velocities {dv:e} apart, bound {bound_v:e}");
    assert!(dx <= bound_x, "positions {dx:e} apart, bound {bound_x:e}");
}

/// Error side: a body at rest two cells off a wall, out of reach of the walls' rule (the shell is
/// 1.5 cells and its stencil 1.5 cells, but a resting body's nodes have no speed below the bound),
/// steps bit for bit as the same body with no walls.
#[test]
fn a_body_resting_two_cells_off_a_wall_steps_as_without_it() {
    let mut walled = world([0.0, 0.0], None);
    walled
        .set_walls(half_plane([0.0, 0.1], [0.0, 1.0]), fx(MU))
        .expect("valid walls");
    let mut free = world([0.0, 0.0], None);
    for w in [&mut walled, &mut free] {
        block(
            w,
            [0.2, 0.1 + 2.0 * CELL],
            [1.0, 0.0],
            [0.0, 1.0],
            [0.0, 0.0],
        );
    }
    for step in 0..300 {
        walled.step().expect("step");
        free.step().expect("step");
        assert_eq!(walled.particles(), free.particles(), "step {step}");
    }
}

/// Error side: a body thrown at a wall at 1 m/s is not slowed before it is near: while every
/// particle is more than 1.6 cells off the wall, no node its stencil reads is nearer than
/// `|v| dt` (the rule's bound `−d/dt` is then below `−|v|`), so it steps bit for bit as the same
/// body with no walls; it does come nearer later (checked), so the comparison ran.
#[test]
fn a_body_thrown_at_a_wall_is_not_slowed_before_it_is_near() {
    let row = 0.1;
    let mut walled = world([0.0, 0.0], None);
    walled
        .set_walls(half_plane([0.0, row], [0.0, 1.0]), fx(MU))
        .expect("valid walls");
    let mut free = world([0.0, 0.0], None);
    for w in [&mut walled, &mut free] {
        block(
            w,
            [0.2, row + 4.0 * CELL],
            [1.0, 0.0],
            [0.0, 1.0],
            [0.0, -1.0],
        );
    }
    let (mut compared, mut reached) = (0usize, false);
    for step in 0..400 {
        walled.step().expect("step");
        free.step().expect("step");
        let lowest = free
            .particles()
            .iter()
            .map(|p| p.x[1].to_f64())
            .fold(f64::INFINITY, f64::min);
        if lowest - row > 1.6 * CELL {
            assert_eq!(walled.particles(), free.particles(), "step {step}");
            compared += 1;
        } else {
            reached = true;
            break;
        }
    }
    assert!(compared > 10, "compared {compared} steps");
    assert!(reached, "the body never came near the wall");
}

/// A particle faster than the walls' shell per step (`1.5 Δx / Δt`) is refused before any
/// particle is written, with walls and without: three lone particles, the middle one (not the
/// first or the last) thrown at twice that speed; the error names it and the world is bit for
/// bit as before (its snapshot too). Just under the bound the same world steps.
#[test]
fn a_particle_faster_than_the_shell_per_step_is_refused_and_changes_nothing() {
    let reach = 1.5 * CELL / dt();
    for walled in [false, true] {
        let build = |fast: f64| {
            let mut w = world([0.0, 0.0], None);
            if walled {
                w.set_walls(half_plane([0.0, 0.1], [0.0, 1.0]), fx(MU))
                    .expect("valid walls");
            }
            for (k, x) in [0.2, 0.3, 0.4].into_iter().enumerate() {
                let v = if k == 1 { fast } else { 0.1 * reach };
                w.add_particle([fx(x), fx(0.3)], [fx(v), fx(0.0)], fx(CELL * CELL / 4.0));
            }
            w
        };
        let mut w = build(2.0 * reach);
        let before = w.clone();
        let snap = w.snapshot();
        let got = w.step();
        assert!(
            matches!(got, Err(Mpm2dError::CflExceeded { particle: 1 })),
            "walled {walled}: {got:?}"
        );
        assert_eq!(
            w, before,
            "walled {walled}: the refused step changed the world"
        );
        assert_eq!(
            w.snapshot(),
            snap,
            "walled {walled}: the refused step changed the snapshot"
        );
        build(0.9 * reach)
            .step()
            .expect("a particle under the bound steps");
    }
}

/// Coulomb's cut is `μ` times the part of the normal speed the rule removes, not `μ |v·n|`: a
/// body sliding at 3 m/s and closing on a wall at 5 m/s, the wall's surface 0.1 cell below a node
/// row (so that row's nodes are outside it, at `d = 0.1 Δx`, and the rule only clips their speed
/// below `−d/Δt`). With no gravity the momentum changes only by the walls' impulses, and per node
/// the tangential impulse is at most `μ` times the normal one, so over a step
/// `|ΔP_t| ≤ μ ΔP_n` (plus the rounding of the momentum sums). Charging `μ |v·n|` breaks it at
/// the shell's nodes.
#[test]
fn friction_takes_mu_times_the_removed_normal_speed() {
    let row = 0.1 - 0.1 * CELL;
    let mut w = world([0.0, 0.0], None);
    w.set_walls(half_plane([0.0, row], [0.0, 1.0]), fx(MU))
        .expect("valid walls");
    block(
        &mut w,
        [0.2, 0.1 + 2.0 * CELL],
        [1.0, 0.0],
        [0.0, 1.0],
        [3.0, -5.0],
    );
    let (mut compared, mut largest) = (0usize, 0.0f64);
    for step in 0..200 {
        let before = w.momentum();
        w.step().expect("step");
        let after = w.momentum();
        let (dt_, dn) = (
            (after[0] - before[0]).to_f64(),
            (after[1] - before[1]).to_f64(),
        );
        if dn > 1e-12 {
            compared += 1;
            largest = largest.max(dt_.abs() / dn);
            assert!(
                dt_.abs() <= MU * dn + 1e-12,
                "step {step}: tangential impulse {dt_:e} over μ times the normal {dn:e}"
            );
        }
    }
    println!("friction: {compared} steps with a wall impulse, largest |ΔP_t| / ΔP_n {largest:.4} (μ {MU})");
    assert!(compared > 0, "the body never touched the wall");
}

/// The deepest (in cells, at every step) any particle centre goes past two walls meeting at a
/// right angle at `(c, c)` (a quarter of the domain solid), a block thrown at it at `speed` along
/// the diagonal and pulled into it by `pull` (m/s², along the diagonal), over `steps` steps
fn corner_deepest(c: f64, speed: f64, pull: f64, steps: usize) -> f64 {
    let corner = move |x: V2| {
        let (dx, dy) = (x[0] - fx(c), x[1] - fx(c));
        if dx >= Fix128::ZERO && dy >= Fix128::ZERO {
            if dx < dy {
                (dx, [Fix128::ONE, Fix128::ZERO])
            } else {
                (dy, [Fix128::ZERO, Fix128::ONE])
            }
        } else if dx < Fix128::ZERO && dy < Fix128::ZERO {
            let r = (dx * dx + dy * dy).sqrt();
            if r == Fix128::ZERO {
                (Fix128::ZERO, [Fix128::ONE, Fix128::ONE])
            } else {
                (-r, [-dx / r, -dy / r])
            }
        } else if dx < Fix128::ZERO {
            (dx, [Fix128::ONE, Fix128::ZERO])
        } else {
            (dy, [Fix128::ZERO, Fix128::ONE])
        }
    };
    let g = -pull / std::f64::consts::SQRT_2;
    let mut w = world([g, g], None);
    w.set_walls(corner, fx(MU)).expect("valid walls");
    let v = -speed / std::f64::consts::SQRT_2;
    block(
        &mut w,
        [c + 2.0 * CELL, c + 2.0 * CELL],
        [1.0, 0.0],
        [0.0, 1.0],
        [v, v],
    );
    let mut deepest = f64::NEG_INFINITY;
    for _ in 0..steps {
        w.step().expect("step");
        for p in w.particles() {
            deepest = deepest.max(-corner(p.x).0.to_f64() / CELL);
        }
    }
    deepest
}

/// A short corner scene for every push, the measured cause in small: the walls' corner a
/// nanometre inside the node lines (`c = 0.1 − 1e-9` m), so the nodes on those lines read a
/// distance of `+1e-9` m, as the f32 field's rounding made them read in the pipe (+4.7e-9 to
/// +1.9e-8 m). A block thrown at 1 m/s and pulled at 30 m/s² into the corner, 300 steps.
/// Measured 2026-12-16: the continuous rule keeps every centre 0.7345 cells outside; the sign
/// test (nodes at `d > 0` get no normal) lets it 0.2880 cells in. The deepest may not exceed
/// the ratchet (lowered only), and every centre stays outside the solid.
#[test]
fn a_block_pulled_into_a_corner_just_inside_the_node_lines_stays_within_its_ratchet() {
    const RATCHET: f64 = -0.73;
    let deepest = corner_deepest(0.1 - 1.0e-9, 1.0, 30.0, 300);
    println!("corner: deepest {deepest:.4} cells past the walls");
    assert!(deepest > -1.0, "the block never came near the corner");
    assert!(
        deepest <= 0.0,
        "a centre went {deepest:.4} cells into the solid"
    );
    assert!(
        deepest <= RATCHET,
        "deepest {deepest:.4} cells, ratchet {RATCHET}"
    );
}

/// The step's largest particle speed, read with [`Mpm2d::step_with_loads_fastest`], is the
/// speed the CFL refusal compares: two lone particles (no gravity, no stress: one particle's
/// F stays I), a slow one near the grid's origin (its nodes are visited first) and a fast one
/// far from it. Each node holds one particle's mass and momentum with `C = 0` (the first step),
/// so its velocity is that particle's: the step reports the fast one's speed (to the rounding of
/// `m v / m` and the square root, a few `2^-64`, under the f64 to `Fix128` and back
/// conversions, 1e-15 relative; asserted within 1e-12 relative), and the world ends as after
/// `step_with_loads` bit for bit. At 0.99
/// of [`Mpm2d::cfl_reach`] the step runs and reports 0.99 of it.
#[test]
fn the_step_reports_its_fastest_particle_and_the_reach() {
    let reach = 1.5 * CELL / dt();
    assert!(
        (w_reach() - reach).abs() <= 1e-12 * reach,
        "{} vs {reach}",
        w_reach()
    );
    let (slow, fast) = (0.1 * reach, 0.6 * reach);
    let build = || {
        let mut w = world([0.0, 0.0], None);
        w.add_particle(
            [fx(0.1), fx(0.1)],
            [fx(slow), fx(0.0)],
            fx(CELL * CELL / 4.0),
        );
        w.add_particle(
            [fx(0.4), fx(0.4)],
            [fx(0.0), fx(-fast)],
            fx(CELL * CELL / 4.0),
        );
        w
    };
    let mut a = build();
    let got = a
        .step_with_loads_fastest(&[])
        .expect("under the reach")
        .to_f64();
    println!("fastest node {got} m/s (fast particle {fast}, slow {slow}, reach {reach})");
    assert!(
        (got - fast).abs() <= 1e-12 * fast,
        "reported {got}, the fast particle moves at {fast}"
    );
    let mut b = build();
    b.step().expect("under the reach");
    assert_eq!(a, b, "the reporting step left a different world");
    let mut c = world([0.0, 0.0], None);
    c.add_particle(
        [fx(0.3), fx(0.3)],
        [fx(0.99 * reach), fx(0.0)],
        fx(CELL * CELL / 4.0),
    );
    let near = c
        .step_with_loads_fastest(&[])
        .expect("just under the reach")
        .to_f64();
    assert!(
        (near - 0.99 * reach).abs() <= 1e-12 * reach,
        "{near} vs {}",
        0.99 * reach
    );
}

/// The reported speed is the particles' largest, not a node's: a block squeezed along x (its
/// velocity `−k (x − x₀)`) builds stress, and the nodes at the edge of its support carry the
/// stress force over little mass, so some node moves faster than every particle. Over 6 steps
/// the step reports, bit for bit, the largest particle speed of the particles it wrote (a
/// report of the largest node speed fails it: the mutant that returns the node maximum is red
/// here, measured).
#[test]
fn the_step_reports_the_fastest_particle_not_a_node() {
    let mut w = world([0.0, 0.0], None);
    block(&mut w, [0.2, 0.2], [1.0, 0.0], [0.0, 1.0], [0.0, 0.0]);
    let x0 = 0.2 + W / 2.0;
    let squeezed: Vec<_> = w
        .particles()
        .iter()
        .map(|p| {
            let mut q = *p;
            q.v = [fx(-40.0 * (p.x[0].to_f64() - x0)), Fix128::ZERO];
            q
        })
        .collect();
    let mut w2 = world([0.0, 0.0], None);
    for p in &squeezed {
        w2.add_particle(p.x, p.v, p.area0);
    }
    let mut compared = 0;
    for step in 0..6 {
        let got = w2.step_with_loads_fastest(&[]).expect("under the reach");
        let most = w2
            .particles()
            .iter()
            .map(|p| (p.v[0] * p.v[0] + p.v[1] * p.v[1]).sqrt())
            .max()
            .expect("particles");
        assert_eq!(
            got, most,
            "step {step}: reported {got:?}, the particles' largest {most:?}"
        );
        compared += 1;
    }
    assert_eq!(compared, 6);
}

/// A snapshot holding a particle with `det F <= 0` is refused (`Inverted`): a step's refusal of
/// an inverting increment `I + Δt C` reads the new F's determinant, which has the increment's
/// sign only while every stored F has `det F > 0`. One particle's F set to diag(1, −1) in the
/// bytes (its F₁₁ is number 12 + 13 of the snapshot, each number 16 bytes after the 6-byte
/// header: the high i64 then the low u64, little-endian); the same bytes with F₁₁ = 1 restore.
#[test]
fn a_snapshot_with_an_inverted_particle_is_refused() {
    let mut w = world([0.0, 0.0], None);
    w.add_particle(
        [fx(0.3), fx(0.3)],
        [fx(0.0), fx(0.0)],
        fx(CELL * CELL / 4.0),
    );
    let mut snap = w.snapshot();
    let at = 6 + 16 * (12 + 13);
    assert_eq!(
        &snap[at..at + 8],
        &1i64.to_le_bytes(),
        "the bytes read are not F₁₁ = 1"
    );
    assert_eq!(
        &snap[at + 8..at + 16],
        &0u64.to_le_bytes(),
        "the bytes read are not F₁₁ = 1"
    );
    Mpm2d::restore(&snap).expect("the untouched snapshot restores");
    snap[at..at + 8].copy_from_slice(&(-1i64).to_le_bytes());
    let got = Mpm2d::restore(&snap);
    assert!(
        matches!(got, Err(Mpm2dError::Inverted { particle: 0 })),
        "{:?}",
        got.map(|_| ())
    );
}

fn w_reach() -> f64 {
    world([0.0, 0.0], None).cfl_reach().to_f64()
}

#[test]
#[ignore = "prototype table"]
fn zz_contact_table() {
    use alice_physics_core::mpm2d::probe;
    let (na, nb) = ((W / CELL).round() as usize * 2, (H / CELL).round() as usize * 2);
    let q = CELL / 4.0;
    // name, degrees, friction, speed along, start of the bottom row above the face, raised particle, seconds
    let scenes = [("flat-contact", 0.0f64, MU, 0.0, 0.0, false, 0.8), ("flat-thrown", 0.0, MU, -0.5, 0.0, false, 0.8), ("flat-drop", 0.0, MU, 0.0, q, false, 0.8), ("flat-mu0", 0.0, 0.0, 0.0, 0.0, false, 0.4), ("flat-rough", 0.0, MU, 0.0, 0.0, true, 0.8),
        ("20-contact", 20.0, MU, 0.0, 0.0, false, 0.8), ("33-mu.5", 33.0, MU, 0.0, 0.0, false, 0.4), ("33-mu.25", 33.0, MU / 2.0, 0.0, 0.0, false, 0.4), ("33-mu0", 33.0, 0.0, 0.0, 0.0, false, 0.4)];
    for (name, deg, mu, v0, start, rough, time) in scenes {
        let theta = deg.to_radians();
        let (s, c) = theta.sin_cos();
        let (t, n) = ([c, s], [-s, c]);
        let p0 = [0.50, 0.42];
        let mut w = world([0.0, -G], None);
        w.set_walls(half_plane(p0, n), fx(mu)).expect("walls");
        let a0 = 0.06 - W / 2.0;
        let corner = [p0[0] + a0 * t[0] + (start - q) * n[0], p0[1] + a0 * t[1] + (start - q) * n[1]];
        if rough {
            for i in 0..na { for j in 0..nb {
                let (x, mut h) = ((i as f64 + 0.5) * CELL / 2.0, (j as f64 + 0.5) * CELL / 2.0);
                if i == na / 2 && j == 0 { h += q; }
                w.add_particle([fx(corner[0] + x * t[0] + h * n[0]), fx(corner[1] + x * t[1] + h * n[1])], [Fix128::ZERO; 2], fx(CELL * CELL / 4.0));
            } }
        } else { block(&mut w, corner, t, n, [v0, 0.0]); }
        let hn = |w: &Mpm2d, i: usize, j: usize| { let x = w.particles()[i * nb + j].x; (x[0].to_f64() - p0[0]) * n[0] + (x[1].to_f64() - p0[1]) * n[1] };
        let row = |w: &Mpm2d, j: usize| (0..na).map(|i| hn(w, i, j)).sum::<f64>() / na as f64;
        let along = |w: &Mpm2d| { let e = centre_of_mass(w); e[0] * t[0] + e[1] * t[1] };
        let hgt0 = row(&w, nb - 1) - row(&w, 0);
        let x0 = along(&w);
        let mgdt = w.mass().to_f64() * G * c * dt();
        let steps = (time / dt()).round() as usize;
        let (mut low, mut sq, mut a, mut rn, mut rt, mut gain, mut over, mut load, mut lam, mut nl, mut kmax) = (f64::MAX, 0.0f64, vec![], 0.0f64, 0.0f64, f64::MIN, f64::MIN, 0.0f64, 0.0f64, 0usize, 0.0f64);
        let mut bump = vec![]; let mut half = 0.0; let mut lowhalf = 0.0; let mut end = None;
        let clock = std::time::Instant::now();
        for k in 1..=steps {
            if let Err(e) = w.step() { end = Some((k, e)); break; }
            for i in 0..na { low = low.min(hn(&w, i, 0)); }
            sq = sq.max((row(&w, nb - 1) - row(&w, 0) - hgt0).abs());
            let z = probe::last();
            rn = rn.max(z[0]); rt = rt.max(z[1]); gain = gain.max(z[3]); over = over.max(z[4]); load = load.max(z[5]);
            kmax = kmax.max(w.kinetic_energy().to_f64());
            if k > steps * 3 / 4 { lam += z[2]; nl += 1; }
            if k == steps / 2 { half = along(&w); lowhalf = row(&w, 0); }
            for m in [0.1, 0.15, 0.2] { if k == (m / dt()).round() as usize { a.push(along(&w)); } }
            if rough && [1usize, 30, 100, 300, 1000, steps].contains(&k) { bump.push((k, (hn(&w, na / 2, 0) * 1e6).round())); }
        }
        let us = clock.elapsed().as_secs_f64() * 1e6 / steps as f64;
        let acc = if a.len() > 2 { -(a[2] - 2.0 * a[1] + a[0]) / 0.0025 } else { f64::NAN };
        let imp = if start > 0.0 { (2.0 * G * c * start).sqrt() / (p_modulus() / RHO).sqrt() * (H + CELL) } else { 0.0 };
        println!("CT m{} it{} o{} p{} {name}: end {end:?} | tilt {:+.5} | low {:+.5} lastrow half {:+.5} end {:+.5} | squeeze {:.4} of {:.4} | acc {acc:.4} coul {:.4} | along total {:+.5} 2nd half {:+.5} mm | KEmax {kmax:.2e} end {:.2e} | rn {rn:.2e} rt {rt:.2e} m/s (rn.dt {:.1e} cell) | dE max {gain:+.2e} over slack {over:+.2e} J/m | load err {:.1e} | mean lam/Mgcdt {:.5} | {us:.0} us {} ",
            probe::mode(), probe::iters(), probe::order(), u8::from(probe::push()), (hn(&w, na - 1, 0) - hn(&w, 0, 0)) * 1e3, low * 1e3, lowhalf * 1e3, row(&w, 0) * 1e3, sq * 1e3, (height_wobble(theta) + imp) * 1e3,
            (G * (theta.sin() - mu * theta.cos())).max(0.0), (along(&w) - x0) * 1e3, (along(&w) - half) * 1e3, w.kinetic_energy().to_f64(), rn * dt() / CELL, load / mgdt, lam / nl.max(1) as f64 / mgdt,
            if rough { format!("| bump um {bump:?}") } else { String::new() });
    }
}
