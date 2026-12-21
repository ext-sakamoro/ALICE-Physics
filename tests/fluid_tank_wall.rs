//! The tank wall of the water (`Fluid::with_tank`): a solid's contact that pushes centres
//! through the wall is held by the tank; the tank is configuration, so a world's snapshot
//! of tank water round-trips and is refused by water without that tank; a centre outside
//! the tank before a step is a fault of the resident.
//!
//! The counts of centres outside are taken here with plain `f64` comparisons against the
//! tank faces, independent of `Fluid::escaped` and `Tank::outside`.
//!
//! Author: Moroya Sakamoto

use alice_physics_core::fluid::{Fluid, FluidConfig};
use alice_physics_core::fluid_participant::FluidParticipant;
use alice_physics_core::math::{Fix128, Vec3Fix};
use alice_physics_core::solver::WorldSnapshotError;
use alice_physics_core::solver::{PhysicsWorld, SolverConfig};
use alice_physics_core::world_participant::{ParticipantFault, StateError, WorldFault};

#[path = "support/fluid_cube_fixture.rs"]
mod fixture;
use fixture::{box_sdf, collider, fx, v};

/// Read-back tolerance (m), as in `tests/analytic_fluid_tank_containment.rs`
const TOL: f64 = 1e-12;
const S: f64 = 0.1;
/// The tank `[0, 0.8] x [0, 1.6] x [0, 0.8]` (open at the top)
const HI: [f64; 3] = [0.8, 1.6, 0.8];

fn config() -> FluidConfig {
    let s = fx(S);
    let h = s * Fix128::from_int(2);
    FluidConfig {
        rest_spacing: s,
        kernel_radius: h,
        rest_density: fx(1000.0),
        particle_mass: FluidConfig::lattice_mass(fx(1000.0), h, s),
        gravity: v(0.0, -10.0, 0.0),
        ..FluidConfig::default()
    }
}

/// 8 x 4 x 8 particles on the lattice `(i + 1/2) s`, filling the tank floor
fn block() -> Vec<Vec3Fix> {
    let mut pts = Vec::new();
    for i in 0..8 {
        for j in 0..4 {
            for k in 0..8 {
                let at = |n: i32| (f64::from(n) + 0.5) * S;
                pts.push(v(at(i), at(j), at(k)));
            }
        }
    }
    pts
}

fn hi() -> Vec3Fix {
    v(HI[0], HI[1], HI[2])
}

fn tank_water(pts: Vec<Vec3Fix>) -> Fluid {
    let wall = Fluid::box_boundary(Vec3Fix::ZERO, hi(), fx(S), 2);
    Fluid::new(pts, config())
        .with_boundary(wall)
        .with_tank(Vec3Fix::ZERO, hi())
        .expect("a tank with positive sides")
}

/// Centres outside the tank, counted with `f64` comparisons (the top is open)
fn outside(positions: &[Vec3Fix]) -> usize {
    positions
        .iter()
        .filter(|p| {
            let c = [p.x.to_f64(), p.y.to_f64(), p.z.to_f64()];
            c[0] < -TOL || c[0] > HI[0] + TOL || c[1] < -TOL || c[2] < -TOL || c[2] > HI[2] + TOL
        })
        .count()
}

/// The solid slab `x in [-0.02, 0.2]` across the whole tank: the centres of the first column
/// (`x = 0.05`) are inside it and nearest its `-x` face, so its contact puts them at
/// `x = -0.02`, outside the tank
const SLAB_LO: [f32; 3] = [-0.02, -1.0, -1.0];
const SLAB_HI: [f32; 3] = [0.2, 3.0, 2.0];

fn slab_signed(p: [f64; 3]) -> f64 {
    let q: Vec<f64> = (0..3)
        .map(|i| (f64::from(SLAB_LO[i]) - p[i]).max(p[i] - f64::from(SLAB_HI[i])))
        .collect();
    let out = q
        .iter()
        .map(|x| {
            let y = x.max(0.0);
            y * y
        })
        .sum::<f64>()
        .sqrt();
    out + q.iter().copied().fold(f64::MIN, f64::max).min(0.0)
}

#[test]
fn a_solid_that_pushes_centres_through_the_wall_does_not_take_them_out() {
    let pts = block();
    // the scene does what it is for: some centres start inside the slab, nearer its -x face
    // (pushed out of the tank by the contact) than any other face
    let pushed_out = pts
        .iter()
        .filter(|p| {
            let c = [p.x.to_f64(), p.y.to_f64(), p.z.to_f64()];
            let inside = slab_signed(c) < 0.0;
            let to_minus_x = c[0] - f64::from(SLAB_LO[0]);
            let others = [
                f64::from(SLAB_HI[0]) - c[0],
                c[1] - f64::from(SLAB_LO[1]),
                f64::from(SLAB_HI[1]) - c[1],
                c[2] - f64::from(SLAB_LO[2]),
                f64::from(SLAB_HI[2]) - c[2],
            ];
            inside && others.iter().all(|d| to_minus_x < *d)
        })
        .count();
    assert_eq!(pushed_out, 4 * 8, "the first column, 4 high and 8 deep");
    let slab = collider(|p| box_sdf(p, SLAB_LO, SLAB_HI));
    let mut fluid = tank_water(pts)
        .with_sdf_body(slab, v(-0.3, -0.3, -0.3), v(1.1, 1.9, 1.1))
        .expect("a field without walls");
    let mut read = 0usize;
    for frame in 0..10 {
        fluid.step(fx(1.0 / 60.0)).expect("step");
        read += fluid.positions.len();
        assert_eq!(
            outside(&fluid.positions),
            0,
            "frame {frame}: a centre left the tank"
        );
        assert_eq!(
            fluid.escaped(),
            0,
            "frame {frame}: the guard counts none either"
        );
    }
    assert_eq!(read, 10 * 256, "compared every centre of every frame");
}

#[test]
fn escaped_counts_a_centre_written_outside_the_tank() {
    let mut fluid = tank_water(block());
    assert_eq!(fluid.escaped(), 0);
    fluid.positions[3] = v(-0.01, 0.2, 0.2);
    fluid.positions[7] = v(0.4, 0.2, 0.85);
    // above the rim is not outside: the top is open
    fluid.positions[9] = v(0.4, 2.5, 0.4);
    assert_eq!(outside(&fluid.positions), 2);
    assert_eq!(fluid.escaped(), 2);
}

#[test]
fn water_without_a_tank_counts_none() {
    let mut fluid = Fluid::new(block(), config());
    fluid.positions[0] = v(-5.0, -5.0, -5.0);
    assert_eq!(fluid.escaped(), 0);
}

#[test]
fn a_tank_with_a_side_of_zero_is_refused() {
    let flat = v(0.8, 0.0, 0.8);
    assert!(Fluid::new(block(), config())
        .with_tank(Vec3Fix::ZERO, flat)
        .is_none());
    assert!(Fluid::new(block(), config())
        .with_tank(hi(), Vec3Fix::ZERO)
        .is_none());
}

fn world() -> PhysicsWorld {
    PhysicsWorld::new(SolverConfig {
        substeps: 1,
        gravity: v(0.0, -10.0, 0.0),
        ..SolverConfig::default()
    })
}

/// The resident's tank wall over one world substep, read from its state (layout of
/// `FluidParticipant::write_state`: version u32, digest u64, steps u64, eight ledger
/// vectors (the third is the walls' impulse), then position and velocity per particle)
#[test]
fn the_tank_wall_inside_the_solver_loop_is_the_residents_wall_impulse() {
    // one centre has no neighbour, so the density correction is zero: the only move of its
    // prediction inside the solver loop is the tank wall's. With dt = 1/64 and v0 = -64 the
    // prediction is y = 1/4 - 1 = -3/4, put back on the floor, so v = (0 - 1/4) / dt = -16
    // and the walls' impulse is 3/4 * m / dt^2 * dt = 3/4 * 2 * 64 = 96 = m * (-16 + 64)
    let q = Fix128::from_ratio(1, 4);
    let h = Fix128::from_ratio(1, 2);
    let cfg = FluidConfig {
        substeps: 1,
        gravity: Vec3Fix::ZERO,
        viscosity: Fix128::ZERO,
        vorticity_strength: Fix128::ZERO,
        surface_tension: Fix128::ZERO,
        particle_mass: Fix128::from_int(2),
        ..FluidConfig::default()
    };
    let mut water = Fluid::new(vec![Vec3Fix::new(q, q, h)], cfg)
        .with_tank(Vec3Fix::ZERO, Vec3Fix::from_int(1, 1, 1))
        .expect("a unit box");
    water.velocities = vec![Vec3Fix::from_int(0, -64, 0)];
    let mut w = PhysicsWorld::new(SolverConfig {
        substeps: 1,
        gravity: Vec3Fix::ZERO,
        ..SolverConfig::default()
    });
    w.add_participant_typed(FluidParticipant::new(water).expect("water"))
        .expect("registered");
    let stepped = w.step(Fix128::from_ratio(1, 64));
    assert!(
        stepped.is_ok(),
        "the resident's step is refused: {stepped:?}"
    );
    let b = w.participant_state(0).expect("participant 0 has a state");
    assert_eq!(b.len(), 20 + 8 * 48 + 96, "state length");
    let fix_at = |at: usize| {
        let hi = i64::from_le_bytes(b[at..at + 8].try_into().expect("8 bytes"));
        let lo = u64::from_le_bytes(b[at + 8..at + 16].try_into().expect("8 bytes"));
        Fix128::from_raw(hi, lo)
    };
    let vec_at = |at: usize| Vec3Fix::new(fix_at(at), fix_at(at + 16), fix_at(at + 32));
    let walls = vec_at(20 + 48 * 2);
    let base = 20 + 8 * 48;
    assert_eq!(walls, Vec3Fix::from_int(0, 96, 0), "the ledger's walls");
    assert_eq!(
        vec_at(base),
        Vec3Fix::new(q, Fix128::ZERO, h),
        "on the floor"
    );
    assert_eq!(
        vec_at(base + 48),
        Vec3Fix::from_int(0, -16, 0),
        "the step velocity"
    );
}

fn tank_world() -> PhysicsWorld {
    let mut w = world();
    w.add_participant_typed(FluidParticipant::new(tank_water(block())).expect("water"))
        .expect("registered");
    w
}

#[test]
fn a_tank_world_round_trips_through_its_snapshot() {
    let dt = fx(1.0 / 60.0);
    let mut w = tank_world();
    for _ in 0..5 {
        w.step(dt).expect("step");
    }
    let snap = w.snapshot_world();
    let digest = w.state_digest();
    let mut after = Vec::new();
    for _ in 0..5 {
        w.step(dt).expect("step");
        after.push(w.state_digest());
    }
    assert_ne!(after[4], digest, "the steps move the state");
    let mut r = tank_world();
    r.restore_world(&snap).expect("restored");
    assert_eq!(r.state_digest(), digest);
    for (i, d) in after.iter().enumerate() {
        r.step(dt).expect("step");
        assert_eq!(&r.state_digest(), d, "step {i} after the restore");
    }
}

#[test]
fn a_tank_world_snapshot_is_refused_by_water_without_the_tank() {
    let snap = tank_world().snapshot_world();
    let mut bare = world();
    let wall = Fluid::box_boundary(Vec3Fix::ZERO, hi(), fx(S), 2);
    let water = Fluid::new(block(), config()).with_boundary(wall);
    bare.add_participant_typed(FluidParticipant::new(water).expect("water"))
        .expect("registered");
    let before = bare.state_digest();
    assert_eq!(
        bare.restore_world(&snap),
        Err(WorldSnapshotError::ParticipantState {
            index: 0,
            error: StateError::InvalidValue
        })
    );
    assert_eq!(
        bare.state_digest(),
        before,
        "a refused restore changes nothing"
    );
    // and the reverse: a snapshot without the tank is refused by tank water
    let bare_snap = bare.snapshot_world();
    assert!(tank_world().restore_world(&bare_snap).is_err());
}

#[test]
fn a_tank_at_another_place_refuses_the_snapshot() {
    let snap = tank_world().snapshot_world();
    let mut moved = world();
    let wall = Fluid::box_boundary(Vec3Fix::ZERO, hi(), fx(S), 2);
    let water = Fluid::new(block(), config())
        .with_boundary(wall)
        .with_tank(Vec3Fix::ZERO, v(0.8, 1.7, 0.8))
        .expect("tank");
    moved
        .add_participant_typed(FluidParticipant::new(water).expect("water"))
        .expect("registered");
    assert!(moved.restore_world(&snap).is_err());
}

#[test]
fn a_centre_outside_the_tank_before_a_step_is_a_fault() {
    let mut pts = block();
    pts[5] = v(-0.05, 0.25, 0.25);
    let mut w = world();
    w.add_participant_typed(FluidParticipant::new(tank_water(pts)).expect("water"))
        .expect("registered");
    let before = w.participant_state(0).expect("state");
    assert!(w.step(fx(1.0 / 60.0)).is_err());
    assert!(matches!(
        w.fault(),
        Some(WorldFault::Participant {
            index: 0,
            fault: ParticipantFault::InvalidState,
            ..
        })
    ));
    // the world records the fault (its digest moves); the water itself is not written
    assert_eq!(
        w.participant_state(0).expect("state"),
        before,
        "refused before any write of the water"
    );
    assert!(
        w.step(fx(1.0 / 60.0)).is_err(),
        "a faulted world does not step"
    );
}

/// The column of `tests/analytic_fluid_pbf_density.rs` (4 x 8 x 4 on the floor of a
/// `0.4 x 1.6 x 0.4` tank lined with two shells of boundary particles, default config),
/// with or without the tank wall
fn column(tank: bool) -> Fluid {
    let config = FluidConfig::default();
    let s = config.rest_spacing;
    let half = s / Fix128::from_int(2);
    let n = |k: i64| Fix128::from_int(k) * s;
    let fluid = Fluid::new_block(
        Vec3Fix::new(half, half, half),
        Vec3Fix::new(n(4) - half, n(8) - half, n(4) - half),
        s,
        config,
    );
    let max = Vec3Fix::new(n(4), n(16), n(4));
    let fluid = fluid.with_boundary(Fluid::box_boundary(Vec3Fix::ZERO, max, s, 2));
    if tank {
        fluid.with_tank(Vec3Fix::ZERO, max).expect("tank")
    } else {
        fluid
    }
}

/// The tank keeps the hydrostatic column as it was. The tolerance is derived before the run
/// from what the projection does: it moves only a centre with `d > 0`, so a run in which
/// no centre of the column without the tank ever leaves the box is the same run with the
/// tank, bit for bit (tolerance 0). If some centre does leave, the rest state still balances
/// the weight against the walls whichever of them pushes (boundary particles or the tank,
/// both counted in `boundary_force`), so the floor reaction is held to the weight within
/// the 1 % of the column oracle, and density and rest speed to its bounds.
#[test]
fn the_tank_keeps_the_hydrostatic_column() {
    let dt = Fix128::from_ratio(1, 60);
    let mut bare = column(false);
    let mut held = column(true);
    let s = bare.config.rest_spacing.to_f64();
    let (wx, wz) = (4.0 * s, 4.0 * s);
    let mut crossed = 0usize;
    let mut compared = 0usize;
    let mut last_speed = 0.0f64;
    for frame in 0..900 {
        bare.step(dt).expect("step");
        held.step(dt).expect("step");
        crossed += bare
            .positions
            .iter()
            .filter(|p| {
                let (x, y, z) = (p.x.to_f64(), p.y.to_f64(), p.z.to_f64());
                x < -TOL || x > wx + TOL || y < -TOL || z < -TOL || z > wz + TOL
            })
            .count();
        compared += bare.positions.len();
        assert_eq!(held.escaped(), 0, "frame {frame}");
        if frame >= 840 {
            let v = held
                .velocities
                .iter()
                .map(|v| v.length().to_f64())
                .fold(0.0, f64::max);
            last_speed = last_speed.max(v);
        }
    }
    assert_eq!(compared, 900 * 128);
    let weight = |f: &Fluid| {
        f.particle_count() as f64
            * f.config.particle_mass.to_f64()
            * f.config.gravity.y.to_f64().abs()
    };
    let support = held.boundary_force().y.to_f64() / weight(&held);
    eprintln!("centres of the bare column outside the box, summed over frames: {crossed}; support with the tank {support}");
    if crossed == 0 {
        assert_eq!(
            held.positions, bare.positions,
            "no centre left the box: the same run"
        );
        assert_eq!(held.velocities, bare.velocities);
    } else {
        assert!(
            (support - 1.0).abs() < 0.01,
            "floor reaction / weight {support}"
        );
        assert!(
            last_speed < 0.05,
            "max speed over the last 60 frames {last_speed}"
        );
    }
}

/// A collider of `Fluid::step_with_sdf` is a container: a centre outside it goes back to its
/// surface. A container that lies wholly past the tank's `-x` wall (`x <= -0.02`) takes every
/// centre to `x = -0.02`, outside the tank, after each substep; the tank holds them after the
/// colliders too, so each frame ends with every centre on the wall (`x = 0` exactly, the
/// projection subtracts the excess) and none outside. Without the hold after the colliders all
/// 256 end at `x = -0.02` (measured)
#[test]
fn a_collider_that_pushes_centres_through_the_wall_does_not_take_them_out() {
    let slab = collider(|p| box_sdf(p, [-0.4, -1.0, -1.0], [-0.02, 3.0, 2.0]));
    let mut fluid = tank_water(block());
    let mut read = 0usize;
    for frame in 0..10 {
        fluid
            .step_with_sdf(fx(1.0 / 60.0), core::slice::from_ref(&slab))
            .expect("step");
        read += fluid.positions.len();
        assert_eq!(
            outside(&fluid.positions),
            0,
            "frame {frame}: a centre left the tank"
        );
        let off_wall = fluid.positions.iter().filter(|p| !p.x.is_zero()).count();
        assert_eq!(
            off_wall, 0,
            "frame {frame}: the collider took every centre to the wall"
        );
    }
    assert_eq!(read, 10 * 256, "compared every centre of every frame");
}
