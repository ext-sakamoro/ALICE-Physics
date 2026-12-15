//! The world steps and the particle steps refuse a body that reads a walled
//! SDF field beyond the field's clearance, before anything is written.
//!
//! A walled field ([`SdfField::walled`]) bounds the distance to a piece across
//! a wall only within its clearance: a body trusting one reading within a
//! larger radius can be pushed through a wall. The field here is the floor
//! `y = 0` with clearance 1/4 (walls are not read by these entries, only the
//! clearance), scale 1. The reaches compared with it:
//! - a body without a shape collider is read as a sphere of its collision
//!   radius (the world default is 1/2);
//! - a shape that is read at points (a box) has reach 0;
//! - cloth trusts the distance up to `config.thickness`; deformable bodies and
//!   fluids read points (reach 0).
//!
//! Each refusal is compared with the exact error, and the state is compared
//! bit for bit before and after (nothing was written).
//!
//! The world step checks each body's shape reach plus an upper bound of the
//! speculative margin its contact detection reads with over the step,
//! bounded from the state at the start of the step (oracle: the formula of
//! `PhysicsWorld::step_margin_bound`, recomputed here from each test's own
//! velocity, gravity, `dt` and the width `h` the path's detection uses:
//! `(|v| + |g| |s| dt + |ω| R) h + |g| h²` against a static field). A speed
//! the bound does not cover (a participant's force within the step) is
//! refused where the contact is read and recorded as
//! `WorldFault::WalledReach`: the step ran and wrote the world.

use alice_physics_core::cloth::Cloth;
use alice_physics_core::deformable::DeformableBody;
use alice_physics_core::fluid::{Fluid, FluidConfig, FluidSdfStepRefusal};
use alice_physics_core::math::{Fix128, QuatFix, Vec3Fix};
use alice_physics_core::sdf_collider::{
    SdfCollider, SdfField, WalledBodyRefusal, WalledFieldRefusal,
};
use alice_physics_core::shape::Shape;
use alice_physics_core::solver::{PhysicsConfig, PhysicsWorld, RigidBody};
use alice_physics_core::world_participant::{
    ObservationSink, Participant, ParticipantFault, ParticipantKind, StateError, StepError,
    SubstepCtx, WorldFault,
};
use alice_physics_core::world_shape_query::WalledQueryRefusal;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::Arc;

/// The floor `y = 0`, its walls `clearance` from it. The clearance (f32 bits)
/// is shared with the test, which may change it after the collider was built:
/// `SdfField` answers through `&self`, so the steps read it when they run.
struct Floor {
    clearance: Arc<AtomicU32>,
}

impl SdfField for Floor {
    fn distance(&self, _x: f32, y: f32, _z: f32) -> f32 {
        y
    }
    fn normal(&self, _x: f32, _y: f32, _z: f32) -> (f32, f32, f32) {
        (0.0, 1.0, 0.0)
    }
    fn wall_clearance(&self) -> f32 {
        f32::from_bits(self.clearance.load(Ordering::SeqCst))
    }
}

const CLEAR: f32 = 0.25;

/// A collider over the floor with clearance `CLEAR`, and the floor's clearance.
fn switchable_floor() -> (SdfCollider, Arc<AtomicU32>) {
    let clearance = Arc::new(AtomicU32::new(CLEAR.to_bits()));
    let c = SdfCollider::new_static(
        Box::new(Floor {
            clearance: Arc::clone(&clearance),
        }),
        Vec3Fix::ZERO,
        QuatFix::IDENTITY,
    )
    .expect("clearance 1/4 is positive");
    (c, clearance)
}

fn floor() -> SdfCollider {
    switchable_floor().0
}

/// A collider over a walled field with no clearance: built with a positive
/// one (the constructor refuses clearance 0), the clearance then set to 0.
fn floor_without_clearance() -> SdfCollider {
    let (c, clearance) = switchable_floor();
    clearance.store(0.0_f32.to_bits(), Ordering::SeqCst);
    c
}

fn dt() -> Fix128 {
    Fix128::from_ratio(1, 60)
}

fn above() -> Vec3Fix {
    Vec3Fix::from_int(0, 2, 0)
}

/// A world with the walled floor, then a dynamic body of collision radius
/// `radius` added after it (the add is not refused; the step is).
fn world_with_late_body(radius: Fix128) -> PhysicsWorld {
    let mut w = PhysicsWorld::new(PhysicsConfig::default());
    w.add_sdf_collider(floor())
        .expect("a world without bodies refuses no collider");
    w.add_body_with_radius(RigidBody::new_dynamic(above(), Fix128::ONE), radius);
    w
}

/// oracle: the bound of the speculative margin of a body that starts the
/// step at rest (`v = 0`, `ω = 0`, gravity scale 1) against a static field,
/// from the stated formula: `(|g| dt) h + |g| h²`, `h` the width the path's
/// contact detection uses.
fn margin_bound(h: Fix128) -> Fix128 {
    let g = PhysicsConfig::default().gravity.length();
    g * dt() * h + g * h * h
}

/// The substep width of the default config (the substep loop's detection).
fn substep_h() -> Fix128 {
    dt() / Fix128::from_int(PhysicsConfig::default().substeps as i64)
}

/// The refusal of a body at rest of collision radius `radius`, read with
/// detection width `h`: its radius plus the margin bound, over the clearance.
fn refused_at(radius: Fix128, h: Fix128) -> StepError {
    refused((radius + margin_bound(h)).to_f32())
}

/// Body 0 against collider 0: a reach `reach` over the clearance 1/4.
fn refused(reach: f32) -> StepError {
    StepError::WalledField {
        body: 0,
        collider: 0,
        refusal: WalledFieldRefusal::ReachOverClearance {
            reach,
            clearance: CLEAR,
        },
    }
}

fn half() -> Fix128 {
    Fix128::from_ratio(1, 2)
}

#[test]
fn step_refuses_a_body_added_after_the_walled_collider() {
    let mut w = world_with_late_body(half());
    let before = w.state_digest();
    assert_eq!(w.step(dt()), Err(refused_at(half(), substep_h())));
    assert_eq!(w.state_digest(), before, "nothing was written");
}

#[test]
fn step_n_refuses_at_its_first_step() {
    let mut w = world_with_late_body(half());
    let before = w.state_digest();
    assert_eq!(w.step_n(3, dt()), Err(refused_at(half(), substep_h())));
    assert_eq!(w.state_digest(), before, "nothing was written");
}

#[cfg(feature = "parallel")]
#[test]
fn step_parallel_refuses_a_body_added_after_the_walled_collider() {
    let mut w = world_with_late_body(half());
    let before = w.state_digest();
    assert_eq!(w.step_parallel(dt()), Err(refused_at(half(), substep_h())));
    assert_eq!(w.state_digest(), before, "nothing was written");
}

#[cfg(feature = "gpu-solver-bridge")]
mod bridged {
    use super::*;
    use alice_physics_core::gpu_bridge::{DiffFixture, GpuDivergence, GpuSolverBridge};
    use alice_physics_core::solver::ContactConstraint;

    struct NoOpBridge;

    impl GpuSolverBridge for NoOpBridge {
        fn semantics_id(&self) -> [u8; 32] {
            alice_physics_core::PHYSICS_SEMANTICS_ID
        }
        fn send_island(&mut self, _p: &[[Fix128; 3]], _v: &[[Fix128; 3]]) {}
        fn dispatch_iterations(&mut self, _iters: u32, _dt: Fix128) {}
        fn recv_island(&self, _p: &mut [[Fix128; 3]], _v: &mut [[Fix128; 3]]) {}
        fn assert_bit_exact_vs_cpu(&self, _fixture: &DiffFixture) -> Result<(), GpuDivergence> {
            Ok(())
        }
        fn send_contact_constraints(&mut self, _c: &[ContactConstraint]) {}
        fn send_body_state(&mut self, _p: &[[Fix128; 3]], _i: &[Fix128]) {}
        fn dispatch_contact_solve_iteration(&mut self, _warm_start_factor: Fix128) {}
        fn recv_contact_constraints(&self, _c: &mut [ContactConstraint]) {}
        fn recv_body_positions(&self, _p: &mut [[Fix128; 3]]) {}
    }

    #[test]
    fn step_with_bridge_refuses_a_body_added_after_the_walled_collider() {
        let mut w = world_with_late_body(half());
        let before = w.state_digest();
        assert_eq!(
            w.step_with_bridge(&mut NoOpBridge, dt()),
            Err(refused_at(half(), substep_h()))
        );
        assert_eq!(w.state_digest(), before, "nothing was written");
    }

    #[test]
    fn substep_with_bridge_refuses_a_body_added_after_the_walled_collider() {
        let mut w = world_with_late_body(half());
        let before = w.state_digest();
        // one substep of width `dt`: its detection reads with `h = dt`
        assert_eq!(
            w.substep_with_bridge(&mut NoOpBridge, dt()),
            Err(refused_at(half(), dt()))
        );
        assert_eq!(w.state_digest(), before, "nothing was written");
    }

    #[test]
    fn the_bridged_steps_refuse_a_clearance_lowered_after_the_collider_was_added() {
        let (c, clearance) = switchable_floor();
        let mut w = PhysicsWorld::new(PhysicsConfig::default());
        w.add_sdf_collider(c)
            .expect("a world without bodies refuses no collider");
        w.add_body_with_radius(
            RigidBody::new_dynamic(above(), Fix128::ONE),
            Fix128::from_ratio(1, 4),
        );
        clearance.store(0.0_f32.to_bits(), Ordering::SeqCst);
        let lowered = StepError::WalledField {
            body: 0,
            collider: 0,
            refusal: WalledFieldRefusal::NoClearance { clearance: 0.0 },
        };
        let before = w.state_digest();
        assert_eq!(
            w.step_with_bridge(&mut NoOpBridge, dt()),
            Err(lowered.clone())
        );
        assert_eq!(
            w.substep_with_bridge(&mut NoOpBridge, dt()),
            Err(lowered.clone())
        );
        assert_eq!(w.state_digest(), before, "nothing was written");
    }

    #[test]
    fn the_bridged_steps_run_a_body_within_the_clearance() {
        // radius 1/8 plus the margin bound (at most `dt`-wide reads) is
        // within the clearance 1/4
        assert!(Fix128::from_ratio(1, 8) + margin_bound(dt()) < Fix128::from_f32(CLEAR));
        let mut w = world_with_late_body(Fix128::from_ratio(1, 8));
        assert_eq!(w.step_with_bridge(&mut NoOpBridge, dt()), Ok(()));
        assert_eq!(w.substep_with_bridge(&mut NoOpBridge, dt()), Ok(()));
    }
}

/// A body within the clearance, the floor's clearance then lowered to 0
/// after the collider and the body were added: every step entry reads the
/// field at the start of each step, so it refuses, with nothing written.
#[test]
fn the_steps_refuse_a_clearance_lowered_after_the_collider_was_added() {
    // radius 1/8: with the margin bound of the step still within 1/4
    let eighth = Fix128::from_ratio(1, 8);
    assert!(eighth + margin_bound(substep_h()) < Fix128::from_f32(CLEAR));
    let lowered = StepError::WalledField {
        body: 0,
        collider: 0,
        refusal: WalledFieldRefusal::NoClearance { clearance: 0.0 },
    };
    let world = || {
        let (c, clearance) = switchable_floor();
        let mut w = PhysicsWorld::new(PhysicsConfig::default());
        w.add_sdf_collider(c)
            .expect("a world without bodies refuses no collider");
        w.add_body_with_radius(RigidBody::new_dynamic(above(), Fix128::ONE), eighth);
        (w, clearance)
    };
    let (mut w, clearance) = world();
    assert_eq!(w.step(dt()), Ok(()), "within the clearance the step runs");
    clearance.store(0.0_f32.to_bits(), Ordering::SeqCst);
    let before = w.state_digest();
    assert_eq!(w.step(dt()), Err(lowered.clone()));
    assert_eq!(w.step_n(3, dt()), Err(lowered.clone()));
    #[cfg(feature = "parallel")]
    assert_eq!(w.step_parallel(dt()), Err(lowered.clone()));
    assert_eq!(w.state_digest(), before, "nothing was written");
    clearance.store(CLEAR.to_bits(), Ordering::SeqCst);
    assert_eq!(
        w.step(dt()),
        Ok(()),
        "the clearance restored, the step runs"
    );
}

/// The boundary of the step-start check: a radius `ε` (1e-6) inside
/// `clearance − bound` steps, one `ε` outside it is refused at the start of
/// the step with the reach `radius + bound`, nothing written.
#[test]
fn the_step_start_check_has_its_boundary_at_the_clearance_less_the_margin_bound() {
    let eps = Fix128::from_ratio(1, 1_000_000);
    let edge = Fix128::from_f32(CLEAR) - margin_bound(substep_h());
    let mut w = world_with_late_body(edge - eps);
    let before = w.state_digest();
    assert_eq!(w.step(dt()), Ok(()), "inside the boundary the step runs");
    assert_ne!(w.state_digest(), before, "the step ran");
    assert_eq!(w.fault(), None, "no read within the step was refused");

    let mut w = world_with_late_body(edge + eps);
    let before = w.state_digest();
    assert_eq!(w.step(dt()), Err(refused_at(edge + eps, substep_h())));
    assert_eq!(w.state_digest(), before, "nothing was written");
}

/// A body that starts the step moving: its speed enters the bound, so the
/// step is refused at its start although the radius alone is within the
/// clearance (oracle: `(|v| + |g| dt) h + |g| h²` with this body's `v`).
#[test]
fn a_moving_body_is_refused_at_the_start_of_the_step_with_nothing_written() {
    let radius = Fix128::from_ratio(1, 8);
    let mut body = RigidBody::new_dynamic(above(), Fix128::ONE);
    body.velocity = Vec3Fix::from_int(0, -60, 0);
    let mut w = PhysicsWorld::new(PhysicsConfig::default());
    w.add_sdf_collider(floor()).expect("no bodies");
    w.add_body_with_radius(body, radius);
    let h = substep_h();
    let g = PhysicsConfig::default().gravity.length();
    let speed = Fix128::from_int(60);
    let reach = radius + (speed + g * dt()) * h + g * h * h;
    assert!(
        reach > Fix128::from_f32(CLEAR),
        "the scene crosses the clearance"
    );
    let before = w.state_digest();
    assert_eq!(w.step(dt()), Err(refused(reach.to_f32())));
    assert_eq!(w.state_digest(), before, "nothing was written");
    assert_eq!(w.fault(), None);
}

/// Under the TGS backend the tick detects once with `h = dt`: the bound is
/// taken with that width (a body within the clearance for the substep
/// width is refused for the tick's).
#[test]
fn the_tgs_step_bounds_the_margin_with_the_tick_width() {
    let config = PhysicsConfig {
        solver_backend: alice_physics_core::SolverBackend::Tgs,
        ..PhysicsConfig::default()
    };
    let radius = Fix128::from_f32(CLEAR) - margin_bound(substep_h()) - Fix128::from_ratio(1, 1000);
    assert!(radius + margin_bound(dt()) > Fix128::from_f32(CLEAR));
    let mut w = PhysicsWorld::new(config);
    w.add_sdf_collider(floor()).expect("no bodies");
    w.add_body_with_radius(RigidBody::new_dynamic(above(), Fix128::ONE), radius);
    let before = w.state_digest();
    assert_eq!(w.step(dt()), Err(refused_at(radius, dt())));
    assert_eq!(w.state_digest(), before, "nothing was written");
}

/// Pushes body 0 down with `force` in every substep: a speed the step's
/// bound (taken from the state at its start) does not cover.
struct Push {
    force: Vec3Fix,
}

impl Participant for Push {
    fn kind(&self) -> ParticipantKind {
        ParticipantKind::new(0x5055_5348)
    }
    fn substep(&mut self, ctx: &mut SubstepCtx<'_>, _: Fix128) -> Result<(), ParticipantFault> {
        ctx.add_force(0, self.force)
            .map_err(|_| ParticipantFault::InvalidState)
    }
    fn observe(&self, _: &mut ObservationSink) {}
    fn write_state(&self, _: &mut Vec<u8>) {}
    fn check_state(&self, _: &[u8]) -> Result<(), StateError> {
        Ok(())
    }
    fn read_state(&mut self, _: &[u8]) {}
}

/// A speed change within the step that exceeds the bound: the step-start
/// check passes (the body starts at rest, `1e-3` inside the boundary), a
/// participant then pushes it to tens of metres per second within the first
/// substep, the detection's margin grows past the clearance and the read is
/// refused there. The step runs to its end and returns
/// `StepError::FaultRaised(WorldFault::WalledReach)`, which wrote the world;
/// every later step returns `Faulted` with nothing written.
#[test]
fn a_speed_the_bound_does_not_cover_is_refused_where_the_contact_is_read() {
    let radius = Fix128::from_f32(CLEAR) - margin_bound(substep_h()) - Fix128::from_ratio(1, 1000);
    let mut w = world_with_late_body(radius);
    w.add_participant(Box::new(Push {
        force: Vec3Fix::from_int(0, -10_000, 0),
    }))
    .expect("register");
    let before = w.state_digest();
    let got = w.step(dt());
    let fault = match got {
        Err(StepError::FaultRaised(f)) => f,
        other => panic!("expected a fault raised within the step, got {other:?}"),
    };
    match fault {
        WorldFault::WalledReach {
            body: 0,
            collider: 0,
            refusal: WalledFieldRefusal::ReachOverClearance { reach, clearance },
        } => {
            assert_eq!(clearance, CLEAR);
            assert!(reach > CLEAR, "the read past the clearance: {reach}");
        }
        other => panic!("expected the walled reach of body 0, got {other:?}"),
    }
    assert!(StepError::FaultRaised(fault).wrote_world());
    assert_ne!(w.state_digest(), before, "the step ran and wrote the world");
    assert_eq!(w.fault(), Some(fault), "the fault is recorded");
    let faulted = w.state_digest();
    assert_eq!(w.step(dt()), Err(StepError::Faulted(fault)));
    assert_eq!(w.state_digest(), faulted, "a faulted world is not stepped");
}

/// Not read by the SDF contact path, so not checked: a static body, a sensor
/// and the body that carries the collider, each with the default radius 1/2.
#[test]
fn static_bodies_sensors_and_the_carrier_are_not_checked() {
    let mut w = PhysicsWorld::new(PhysicsConfig::default());
    w.add_sdf_collider(floor()).expect("no bodies");
    w.add_body(RigidBody::new_static(above()));
    let mut sensor = RigidBody::new_dynamic(above(), Fix128::ONE);
    sensor.is_sensor = true;
    w.add_body(sensor);
    assert_eq!(w.step(dt()), Ok(()));

    let mut w = PhysicsWorld::new(PhysicsConfig::default());
    let carrier = w.add_body(RigidBody::new_dynamic(above(), Fix128::ONE));
    let mut moving = floor();
    moving.body_index = carrier;
    w.add_sdf_collider(moving)
        .expect("the carrier does not read its own field");
    assert_eq!(w.step(dt()), Ok(()));
}

/// A box is read at points (reach 0): within any positive clearance, though a
/// body without a shape would be read at the default radius 1/2.
#[test]
fn a_box_body_is_read_at_points() {
    let mut w = PhysicsWorld::new(PhysicsConfig::default());
    w.add_sdf_collider(floor()).expect("no bodies");
    w.add_shaped_body(
        &Shape::Box {
            half_extents: Vec3Fix::from_int(1, 1, 1),
        },
        Fix128::ONE,
        above(),
    )
    .expect("a box has a mass");
    assert_eq!(w.step(dt()), Ok(()));
}

#[test]
fn add_sdf_collider_refuses_a_collider_an_existing_body_reads_beyond_its_clearance() {
    let mut w = PhysicsWorld::new(PhysicsConfig::default());
    w.add_body_with_radius(RigidBody::new_dynamic(above(), Fix128::ONE), half());
    let before = w.state_digest();
    assert_eq!(
        w.add_sdf_collider(floor()),
        Err(WalledBodyRefusal {
            body: 0,
            refusal: WalledFieldRefusal::ReachOverClearance {
                reach: 0.5,
                clearance: CLEAR,
            },
        })
    );
    assert_eq!(w.sdf_colliders.len(), 0, "the collider was not added");
    assert_eq!(w.state_digest(), before, "nothing was written");
    w.bodies[0].is_sensor = true;
    assert_eq!(w.add_sdf_collider(floor()), Ok(0), "a sensor is not read");
}

fn cloth() -> Cloth {
    Cloth::new_grid(
        above(),
        Fix128::ONE,
        Fix128::ONE,
        3,
        3,
        Fix128::from_ratio(1, 100),
    )
}

/// Cloth trusts the distance up to its thickness: 1/4 (the clearance) steps,
/// 1/2 is refused with nothing written.
#[test]
fn cloth_step_with_sdf_refuses_a_thickness_over_the_clearance() {
    let colliders = [floor()];
    let mut c = cloth();
    c.config.thickness = Fix128::from_ratio(1, 4);
    let start = c.positions.clone();
    assert_eq!(c.step_with_sdf(dt(), &colliders), Ok(()));
    assert_ne!(c.positions, start, "the step ran");

    let mut c = cloth();
    c.config.thickness = half();
    let start = c.positions.clone();
    let velocities = c.velocities.clone();
    assert_eq!(
        c.step_with_sdf(dt(), &colliders),
        Err(WalledQueryRefusal {
            collider: 0,
            refusal: WalledFieldRefusal::ReachOverClearance {
                reach: 0.5,
                clearance: CLEAR,
            },
        })
    );
    assert_eq!(c.positions, start, "nothing was written");
    assert_eq!(c.velocities, velocities, "nothing was written");
}

/// Deformable bodies read points: a positive clearance steps, a walled field
/// with no clearance is refused with nothing written.
#[test]
fn deformable_step_with_sdf_refuses_a_field_without_clearance() {
    let cube = || DeformableBody::new_cube(above(), Fix128::from_ratio(1, 4), Fix128::ONE);
    let mut d = cube();
    let start = d.positions.clone();
    assert_eq!(d.step_with_sdf(dt(), &[floor()]), Ok(()));
    assert_ne!(d.positions, start, "the step ran");

    let mut d = cube();
    let start = d.positions.clone();
    assert_eq!(
        d.step_with_sdf(dt(), &[floor(), floor_without_clearance()]),
        Err(WalledQueryRefusal {
            collider: 1,
            refusal: WalledFieldRefusal::NoClearance { clearance: 0.0 },
        })
    );
    assert_eq!(d.positions, start, "nothing was written");
}

/// Fluid particles are points: as for deformable bodies.
#[test]
fn fluid_step_with_sdf_refuses_a_field_without_clearance() {
    // a block from `above()` to `above() + (1/10, 1/10, 1/10)` at spacing 1/10: the lattice
    // points 0 and 1/10 on each axis, so 2 x 2 x 2 = 8 particles (the second argument of
    // `new_block` is the far corner, not the extent)
    let block = || {
        let tenth = Fix128::from_ratio(1, 10);
        Fluid::new_block(
            above(),
            above() + Vec3Fix::new(tenth, tenth, tenth),
            tenth,
            FluidConfig::default(),
        )
    };
    let mut f = block();
    assert_eq!(f.particle_count(), 8, "the scene holds particles");
    let start = f.positions.clone();
    assert_eq!(f.step_with_sdf(dt(), &[floor()]), Ok(()));
    assert_ne!(f.positions, start, "the step ran");

    let mut f = block();
    assert_eq!(f.particle_count(), 8, "the scene holds particles");
    let start = f.positions.clone();
    assert_eq!(
        f.step_with_sdf(dt(), &[floor_without_clearance()]),
        Err(FluidSdfStepRefusal::Collider(WalledQueryRefusal {
            collider: 0,
            refusal: WalledFieldRefusal::NoClearance { clearance: 0.0 },
        }))
    );
    assert_eq!(f.positions, start, "nothing was written");
}

/// The id a collider gets when it is built (a process-wide counter, which
/// depends on the order colliders were built in) only binds a read's token
/// to its collider: two worlds whose colliders were built in the other order
/// step to the same digest and the same snapshot bytes.
#[test]
fn colliders_built_in_another_order_give_the_same_digest_and_snapshot() {
    let (a1, b1) = (floor(), floor());
    let (b2, a2) = (floor(), floor());
    let world = |a: SdfCollider, b: SdfCollider| {
        let mut w = PhysicsWorld::new(PhysicsConfig::default());
        w.add_sdf_collider(a).expect("no bodies");
        w.add_sdf_collider(b).expect("no bodies");
        w.add_body_with_radius(
            RigidBody::new_dynamic(above(), Fix128::ONE),
            Fix128::from_ratio(1, 8),
        );
        for _ in 0..3 {
            w.step(dt()).expect("within the clearance");
        }
        w
    };
    let (first, second) = (world(a1, b1), world(a2, b2));
    assert_eq!(first.state_digest(), second.state_digest());
    assert_eq!(first.snapshot_world(), second.snapshot_world());
}
