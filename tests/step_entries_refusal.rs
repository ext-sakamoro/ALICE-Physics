//! The entry points that step the world for the caller (an input-log replay,
//! the n-body half kick around a step, a netcode frame advance, a vehicle
//! scenario frame and a recording replay) return the step's result, and tell
//! the two kinds of error apart by [`StepError::wrote_world`]:
//!
//! - a refusal made before the step (here [`StepError::WalledField`]: a body of
//!   collision radius 1/2 reads a walled floor whose clearance is 1/4) is found
//!   before the entry writes anything, so the world digest
//!   ([`PhysicsWorld::state_digest`]) and the entry's own state (frame, time,
//!   checksum history, inputs given) are the same before and after, and
//!   `wrote_world()` is `false`;
//! - a fault that arises during the step (here
//!   [`WorldFault::ForceOutOfRange`]: a participant stages a force of `2⁶²` on
//!   a body of mass 1/4, so `F · inv_mass = 2⁶⁴` leaves the range) comes back
//!   after the step wrote the world: `wrote_world()` is `true`, the digest
//!   moved, the entry's own counters did not, and the next call is refused as
//!   [`StepError::Faulted`].
//!
//! The pre-step checks read the bodies' masses, sensor flags, shapes and
//! collision radii, the SDF colliders, the participants' step rules, the
//! substep count and the per-body fields; the half kick, the default netcode
//! applicator and the vehicle update write velocities only. So checking before
//! those writes finds exactly the refusal the step would make after them. A
//! caller's own applicator is the caller's code: the last tooth here adds a
//! body the walled floor refuses, and the frame and the checksum history still
//! stay put while the applicator's write stays (the caller undoes it).

use alice_physics_core::input_log::{InputLog, ReplayError};
use alice_physics_core::math::{Fix128, QuatFix, Vec3Fix};
use alice_physics_core::nbody::DirectSum;
use alice_physics_core::netcode::{
    DeterministicSimulation, FrameInput, InputApplicator, NetcodeConfig,
};
use alice_physics_core::sdf_collider::{SdfCollider, SdfField};
use alice_physics_core::solver::{PhysicsConfig, PhysicsWorld, RigidBody};
use alice_physics_core::vehicle_dynamics::scenario::Scenario;
use alice_physics_core::vehicle_dynamics::surface::{FlatGround, RoadCondition};
use alice_physics_core::vehicle_dynamics::{DriverInput, DynamicVehicle, DynamicVehicleConfig};
use alice_physics_core::world_participant::{
    ObservationSink, Participant, ParticipantFault, ParticipantKind, StateError, StepError,
    SubstepCtx, WorldFault,
};

/// The floor `y = 0`, its walls 1/4 from it.
struct Floor;

impl SdfField for Floor {
    fn distance(&self, _x: f32, y: f32, _z: f32) -> f32 {
        y
    }
    fn normal(&self, _x: f32, _y: f32, _z: f32) -> (f32, f32, f32) {
        (0.0, 1.0, 0.0)
    }
    fn wall_clearance(&self) -> f32 {
        0.25
    }
}

fn floor() -> SdfCollider {
    SdfCollider::new_static(Box::new(Floor), Vec3Fix::ZERO, QuatFix::IDENTITY)
        .expect("clearance 1/4 is positive")
}

fn dt() -> Fix128 {
    Fix128::from_ratio(1, 60)
}

fn body_at(x: i64) -> RigidBody {
    RigidBody::new_dynamic(Vec3Fix::from_int(x, 2, 0), Fix128::ONE)
}

/// The radius-1/2 body against the 1/4 clearance, as the step reports it.
fn is_walled(e: &StepError) -> bool {
    matches!(
        e,
        StepError::WalledField {
            body: 0,
            collider: 0,
            ..
        }
    )
}

const FORCE_OUT_OF_RANGE: WorldFault = WorldFault::ForceOutOfRange { body: 0 };

/// Stages `2⁶²` along x on body 0 every substep.
struct Shove;

impl Participant for Shove {
    fn kind(&self) -> ParticipantKind {
        ParticipantKind::new(0x5348_4f56)
    }
    fn substep(&mut self, ctx: &mut SubstepCtx<'_>, _h: Fix128) -> Result<(), ParticipantFault> {
        ctx.add_force(
            0,
            Vec3Fix::new(Fix128::from_int(1 << 62), Fix128::ZERO, Fix128::ZERO),
        )
        .map_err(|_| ParticipantFault::InvalidState)
    }
    fn observe(&self, _: &mut ObservationSink) {}
    fn write_state(&self, _: &mut Vec<u8>) {}
    fn check_state(&self, bytes: &[u8]) -> Result<(), StateError> {
        if bytes.is_empty() {
            Ok(())
        } else {
            Err(StateError::Length {
                expected: 0,
                found: bytes.len(),
            })
        }
    }
    fn read_state(&mut self, _: &[u8]) {}
}

/// A body of mass 1/4 at index 0, pushed out of range by [`Shove`].
fn shoved(w: &mut PhysicsWorld) {
    let mut b = body_at(0);
    b.inv_mass = Fix128::from_int(4);
    w.add_body(b);
    w.add_participant(Box::new(Shove)).expect("register");
}

fn walled_world(bodies: usize) -> PhysicsWorld {
    let mut w = PhysicsWorld::new(PhysicsConfig::default());
    w.add_sdf_collider(floor())
        .expect("a world without bodies refuses no collider");
    for i in 0..bodies {
        w.add_body(body_at(3 * i as i64));
    }
    w
}

fn faulting_world(bodies: usize) -> PhysicsWorld {
    let mut w = PhysicsWorld::new(PhysicsConfig::default());
    shoved(&mut w);
    for i in 1..bodies {
        w.add_body(body_at(3 * i as i64));
    }
    w
}

// ---------------------------------------------------------------------------
// InputLog::replay
// ---------------------------------------------------------------------------

fn log() -> InputLog<Vec<u8>> {
    let mut l = InputLog::new();
    l.record(0, vec![1]).expect("forward");
    l.record(2, vec![2]).expect("forward");
    l
}

/// The input sets body 0's velocity: a write the step's checks do not read.
fn push_body(w: &mut PhysicsWorld, given: &mut u32) {
    *given += 1;
    w.bodies[0].velocity = Vec3Fix::from_int(1, 0, 0);
}

#[test]
fn a_replay_refused_before_its_first_step_writes_nothing() {
    let mut w = walled_world(1);
    let before = w.state_digest();
    let mut given = 0;
    let r = log().replay(&mut w, 5, dt(), |w, _| push_body(w, &mut given));
    let Err(ReplayError::Step { step: 0, error }) = r else {
        panic!("refused at step 0, got {r:?}")
    };
    assert!(is_walled(&error), "{error:?}");
    assert!(!error.wrote_world());
    assert_eq!(given, 0, "no input given before a refused step");
    assert_eq!(w.state_digest(), before);
}

#[test]
fn a_replay_whose_step_faults_reports_the_write_and_stops() {
    let mut w = faulting_world(1);
    let before = w.state_digest();
    let mut given = 0;
    let r = log().replay(&mut w, 5, dt(), |w, _| push_body(w, &mut given));
    assert_eq!(
        r,
        Err(ReplayError::Step {
            step: 0,
            error: StepError::FaultRaised(FORCE_OUT_OF_RANGE)
        })
    );
    let Err(ReplayError::Step { error, .. }) = r else {
        unreachable!()
    };
    assert!(error.wrote_world());
    assert_eq!(given, 1, "step 0's input was given, step 2's was not");
    assert_ne!(w.state_digest(), before);
    let again = w.state_digest();
    assert_eq!(
        log().replay(&mut w, 5, dt(), |w, _| push_body(w, &mut given)),
        Err(ReplayError::Step {
            step: 0,
            error: StepError::Faulted(FORCE_OUT_OF_RANGE)
        })
    );
    assert_eq!(w.state_digest(), again, "a faulted world is not touched");
    assert_eq!(given, 1);
}

// ---------------------------------------------------------------------------
// DirectSum::step_world
// ---------------------------------------------------------------------------

fn gravity() -> DirectSum {
    DirectSum::new(Fix128::ONE, Fix128::from_ratio(1, 10)).expect("valid")
}

#[test]
fn an_n_body_step_refused_before_its_half_kick_writes_nothing() {
    // two dynamic bodies, so the half kick would change both velocities
    let mut w = walled_world(2);
    let before = w.state_digest();
    let r = gravity().step_world(&mut w, dt());
    let Err(error) = r else { panic!("refused") };
    assert!(is_walled(&error), "{error:?}");
    assert!(!error.wrote_world());
    assert_eq!(w.state_digest(), before);
}

#[test]
fn an_n_body_step_that_faults_reports_the_write() {
    let mut w = faulting_world(2);
    let before = w.state_digest();
    let r = gravity().step_world(&mut w, dt());
    assert_eq!(r, Err(StepError::FaultRaised(FORCE_OUT_OF_RANGE)));
    assert!(r.unwrap_err().wrote_world());
    assert_ne!(w.state_digest(), before);
    let again = w.state_digest();
    assert_eq!(
        gravity().step_world(&mut w, dt()),
        Err(StepError::Faulted(FORCE_OUT_OF_RANGE))
    );
    assert_eq!(w.state_digest(), again);
}

// ---------------------------------------------------------------------------
// DeterministicSimulation::advance_frame
// ---------------------------------------------------------------------------

fn sim(world: impl FnOnce(&mut PhysicsWorld)) -> DeterministicSimulation {
    let mut s = DeterministicSimulation::new(NetcodeConfig {
        player_count: 1,
        ..NetcodeConfig::default()
    });
    world(&mut s.world);
    s.assign_player_body(0, 0);
    s
}

fn moves() -> Vec<FrameInput> {
    vec![FrameInput::new(0).with_movement(Vec3Fix::from_int(1, 0, 0))]
}

#[test]
fn a_frame_refused_before_its_inputs_writes_nothing_and_keeps_the_frame() {
    let mut s = sim(|w| *w = walled_world(1));
    let before = s.world.state_digest();
    let r = s.advance_frame(&moves());
    let Err(error) = r else { panic!("refused") };
    assert!(is_walled(&error), "{error:?}");
    assert!(!error.wrote_world());
    assert_eq!(s.world.state_digest(), before, "the input was not applied");
    assert_eq!(s.frame(), 0);
    assert_eq!(s.checksum_at(1), None);
}

#[test]
fn a_frame_whose_step_faults_keeps_the_frame_and_the_history() {
    let mut s = sim(|w| *w = faulting_world(1));
    let before = s.world.state_digest();
    let r = s.advance_frame(&moves());
    assert_eq!(r, Err(StepError::FaultRaised(FORCE_OUT_OF_RANGE)));
    assert!(r.unwrap_err().wrote_world());
    assert_ne!(s.world.state_digest(), before);
    assert_eq!(s.frame(), 0);
    assert_eq!(s.checksum_at(1), None);
    let again = s.world.state_digest();
    for _ in 0..3 {
        assert_eq!(
            s.advance_frame(&moves()),
            Err(StepError::Faulted(FORCE_OUT_OF_RANGE))
        );
    }
    assert_eq!(s.world.state_digest(), again);
    assert_eq!(s.frame(), 0);
}

/// A caller's applicator that adds a body the walled floor refuses.
struct AddsAWideBody;

impl InputApplicator for AddsAWideBody {
    fn apply(&self, world: &mut PhysicsWorld, _: u8, _: usize, _: &FrameInput, _: Fix128) {
        world.add_body(body_at(5));
    }
}

#[test]
fn a_refusal_the_applicator_causes_keeps_the_frame_and_leaves_its_write_to_the_caller() {
    let mut s = sim(|w| {
        w.add_sdf_collider(floor())
            .expect("a world without bodies refuses no collider");
        // within the clearance: radius 1/8 against 1/4
        w.add_body_with_radius(body_at(0), Fix128::from_ratio(1, 8));
    });
    s.advance_frame(&moves())
        .expect("the narrow body is within the clearance");
    let before = s.world.state_digest();
    let r = s.advance_frame_with_applicator(&moves(), &AddsAWideBody);
    let Err(error) = r else { panic!("refused") };
    assert!(
        matches!(
            error,
            StepError::WalledField {
                body: 1,
                collider: 0,
                ..
            }
        ),
        "{error:?}"
    );
    assert!(!error.wrote_world(), "the step itself wrote nothing");
    assert_eq!(s.frame(), 1, "the frame did not advance");
    assert_eq!(s.checksum_at(2), None, "nothing was recorded for frame 2");
    assert!(s.checksum_at(1).is_some());
    assert_eq!(s.world.bodies.len(), 2, "the applicator's body stays");
    assert_ne!(s.world.state_digest(), before);
}

// ---------------------------------------------------------------------------
// Scenario::step / step_with / run_tracks
// ---------------------------------------------------------------------------

fn scenario(world: PhysicsWorld) -> Scenario<FlatGround> {
    let mut sc = Scenario::new(
        world,
        FlatGround {
            height: Fix128::ZERO,
        },
        RoadCondition::dry_asphalt(),
        dt(),
    );
    sc.add_vehicle(
        DynamicVehicle::new(DynamicVehicleConfig::passenger_car()),
        RigidBody::new_dynamic(Vec3Fix::from_int(0, 1, 0), Fix128::from_int(1200)),
    );
    sc
}

fn walled_scenario() -> Scenario<FlatGround> {
    let mut w = PhysicsWorld::new(PhysicsConfig::default());
    w.add_sdf_collider(floor())
        .expect("a world without bodies refuses no collider");
    scenario(w)
}

fn throttle() -> DriverInput {
    DriverInput {
        throttle: Fix128::ONE,
        ..DriverInput::default()
    }
}

#[test]
fn scenario_frames_refused_before_the_update_write_nothing() {
    for entry in 0..3 {
        let mut sc = walled_scenario();
        sc.start_recording();
        let before = sc.world.state_digest();
        let input_before = sc.vehicles[0].vehicle.input;
        let mut asked = 0;
        let r = match entry {
            0 => sc.step(&[throttle()]),
            1 => sc.step_with(3, |_, _, _, _| {
                asked += 1;
                throttle()
            }),
            _ => sc.run_tracks(&[&[throttle(); 3]], 3),
        };
        let Err(error) = r else {
            panic!("entry {entry}: refused")
        };
        assert!(
            matches!(
                error,
                StepError::WalledField {
                    body: 0,
                    collider: 0,
                    ..
                }
            ),
            "entry {entry}: {error:?}"
        );
        assert!(!error.wrote_world());
        assert_eq!(sc.world.state_digest(), before, "entry {entry}");
        assert_eq!(sc.vehicles[0].vehicle.input, input_before, "entry {entry}");
        assert_eq!(asked, 0, "entry {entry}: control not asked");
        assert_eq!(sc.frame, 0, "entry {entry}");
        assert_eq!(sc.time, Fix128::ZERO, "entry {entry}");
        let rec = sc.stop_recording().expect("recording");
        assert_eq!(rec.frame_count(), 0, "entry {entry}");
    }
}

#[test]
fn a_scenario_frame_whose_step_faults_keeps_frame_time_and_recording() {
    let mut w = PhysicsWorld::new(PhysicsConfig::default());
    shoved(&mut w);
    let mut sc = scenario(w);
    sc.start_recording();
    let before = sc.world.state_digest();
    let r = sc.step(&[]);
    assert_eq!(r, Err(StepError::FaultRaised(FORCE_OUT_OF_RANGE)));
    assert!(r.unwrap_err().wrote_world());
    assert_ne!(sc.world.state_digest(), before);
    assert_eq!(sc.frame, 0);
    assert_eq!(sc.time, Fix128::ZERO);
    assert_eq!(
        sc.run_tracks(&[], 2),
        Err(StepError::Faulted(FORCE_OUT_OF_RANGE))
    );
    assert_eq!(sc.frame, 0);
    assert_eq!(sc.stop_recording().expect("recording").frame_count(), 0);
}
