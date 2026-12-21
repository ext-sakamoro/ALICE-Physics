//! Scoped mutable access to a registered participant
//! (`PhysicsWorld::with_participant_mut`): the errors, the invariant check
//! after the closure, and the water coupled to a body after it was registered.
//! Also the two ways to register (`add_participant` with a box,
//! `add_participant_typed` with the type): one order, the same checks, the
//! same state bytes, and only a typed one is reachable by its type.

use alice_physics_core::fluid::{Fluid, FluidConfig};
use alice_physics_core::fluid_participant::FluidParticipant;
use alice_physics_core::math::{Fix128, Vec3Fix};
use alice_physics_core::solver::{PhysicsWorld, RigidBody, SolverConfig};
use alice_physics_core::world_participant::{
    ObservationSink, Participant, ParticipantAccessError, ParticipantFault, ParticipantKind, Port,
    PortId, RegisterError, StateError, StepRule, SubstepCtx, WorldFault,
};

#[path = "support/fluid_cube_fixture.rs"]
mod fixture;
use fixture::{box_sdf, collider, fx, v};

/// A participant that does nothing, whose ports a closure can change
struct Probe {
    ports: Vec<Port>,
}

const PROBE: ParticipantKind = ParticipantKind::new(u32::from_be_bytes(*b"PRBE"));

impl Participant for Probe {
    fn kind(&self) -> ParticipantKind {
        PROBE
    }
    fn ports(&self) -> &[Port] {
        &self.ports
    }
    fn substep(&mut self, _ctx: &mut SubstepCtx<'_>, _h: Fix128) -> Result<(), ParticipantFault> {
        Ok(())
    }
    fn observe(&self, _out: &mut ObservationSink) {}
    fn write_state(&self, _out: &mut Vec<u8>) {}
    fn check_state(&self, bytes: &[u8]) -> Result<(), StateError> {
        if bytes.is_empty() {
            Ok(())
        } else {
            Err(StateError::InvalidValue)
        }
    }
    fn read_state(&mut self, _bytes: &[u8]) {}
}

/// A participant that does nothing under a given step rule
struct Ruled(StepRule);

const RULED: ParticipantKind = ParticipantKind::new(u32::from_be_bytes(*b"RULD"));

impl Participant for Ruled {
    fn kind(&self) -> ParticipantKind {
        RULED
    }
    fn step_rule(&self) -> StepRule {
        self.0
    }
    fn ports(&self) -> &[Port] {
        &[]
    }
    fn substep(&mut self, _ctx: &mut SubstepCtx<'_>, _h: Fix128) -> Result<(), ParticipantFault> {
        Ok(())
    }
    fn observe(&self, _out: &mut ObservationSink) {}
    fn write_state(&self, _out: &mut Vec<u8>) {}
    fn check_state(&self, bytes: &[u8]) -> Result<(), StateError> {
        if bytes.is_empty() {
            Ok(())
        } else {
            Err(StateError::InvalidValue)
        }
    }
    fn read_state(&mut self, _bytes: &[u8]) {}
}

fn world() -> PhysicsWorld {
    PhysicsWorld::new(SolverConfig {
        substeps: 1,
        gravity: v(0.0, -10.0, 0.0),
        ..SolverConfig::default()
    })
}

/// Water of 4 x 4 x 4 particles at spacing 0.1 m around the origin, with no tank
fn water() -> FluidParticipant {
    let s = fx(0.1);
    let h = s * Fix128::from_int(2);
    let cfg = FluidConfig {
        rest_spacing: s,
        kernel_radius: h,
        rest_density: fx(1000.0),
        particle_mass: FluidConfig::lattice_mass(fx(1000.0), h, s),
        gravity: v(0.0, -10.0, 0.0),
        ..FluidConfig::default()
    };
    let mut pts = Vec::new();
    for i in 0..4 {
        for j in 0..4 {
            for k in 0..4 {
                pts.push(v(
                    (f64::from(i) - 1.5) * 0.1,
                    (f64::from(j) - 1.5) * 0.1,
                    (f64::from(k) - 1.5) * 0.1,
                ));
            }
        }
    }
    FluidParticipant::new(Fluid::new(pts, cfg)).expect("water")
}

/// A world with the water (participant 0) and a 1 kg body inside it (body 0)
fn wet_world() -> (PhysicsWorld, usize) {
    let mut w = world();
    let body = w.add_body(RigidBody::new(Vec3Fix::ZERO, Fix128::ONE));
    w.add_participant_typed(water()).expect("registered");
    (w, body)
}

fn couple(w: &mut PhysicsWorld, body: usize) -> Result<(), ParticipantAccessError> {
    let id = w.body_stable_id(body).expect("body");
    let reach = v(0.35, 0.35, 0.35);
    let solid = collider(|p| box_sdf(p, [-0.05; 3], [0.05; 3]));
    w.with_participant_mut::<FluidParticipant, _>(0, |f| {
        f.couple(id, solid, -reach, reach).expect("coupled");
    })
}

#[test]
fn an_index_past_the_last_participant_is_out_of_range() {
    let (mut w, _) = wet_world();
    assert_eq!(
        w.with_participant_mut::<FluidParticipant, _>(1, |_| ()),
        Err(ParticipantAccessError::IndexOutOfRange)
    );
}

#[test]
fn a_participant_of_another_type_is_the_wrong_kind() {
    let (mut w, _) = wet_world();
    assert_eq!(
        w.with_participant_mut::<Probe, _>(0, |_| ()),
        Err(ParticipantAccessError::WrongKind)
    );
}

#[test]
fn a_participant_that_changes_its_ports_faults_the_world_and_later_access_is_refused() {
    let mut w = world();
    let i = w
        .add_participant_typed(Probe { ports: Vec::new() })
        .expect("registered");
    // unchanged: the closure's value comes back and no fault is recorded
    assert_eq!(
        w.with_participant_mut::<Probe, _>(i, |p| p.ports.len()),
        Ok(0)
    );
    assert_eq!(w.fault(), None);
    // changed ports: the plan the world fixed at registration no longer holds
    assert_eq!(
        w.with_participant_mut::<Probe, _>(i, |p| p.ports.push(Port::reads(PortId::new(9)))),
        Err(ParticipantAccessError::InvariantChanged)
    );
    assert_eq!(
        w.fault(),
        Some(WorldFault::Participant {
            index: i,
            kind: PROBE,
            fault: ParticipantFault::InvalidState,
        })
    );
    assert!(w.step(fx(1.0 / 60.0)).is_err(), "the world refuses to step");
    assert_eq!(
        w.with_participant_mut::<Probe, _>(i, |_| ()),
        Err(ParticipantAccessError::Faulted),
        "a recorded fault refuses access before anything is touched"
    );
}

#[test]
fn coupling_after_registration_changes_the_digest_and_the_water_pushes_the_body() {
    let (mut w, body) = wet_world();
    let before = w.state_digest();
    couple(&mut w, body).expect("access");
    assert_ne!(
        w.state_digest(),
        before,
        "the coupling is part of the state"
    );

    // the same world without the coupling: the body only falls
    let (mut dry, dry_body) = wet_world();
    let dt = fx(1.0 / 60.0);
    for _ in 0..10 {
        w.step(dt).expect("step");
        dry.step(dt).expect("step");
    }
    let pushed = w.bodies[body].velocity.y - dry.bodies[dry_body].velocity.y;
    // the body sits in the middle of the water, which falls with it: the coupling
    // shows as any staged force; free fall alone gives the dry world's velocity bit
    // for bit
    assert_ne!(
        pushed,
        Fix128::ZERO,
        "the water staged no force on the body"
    );
}

#[test]
fn decoupling_after_coupling_gives_back_the_uncoupled_digest() {
    let (mut w, body) = wet_world();
    let before = w.state_digest();
    couple(&mut w, body).expect("access");
    let id = w.body_stable_id(body).expect("body");
    assert_eq!(
        w.with_participant_mut::<FluidParticipant, _>(0, |f| f.decouple(id)),
        Ok(true)
    );
    assert_eq!(w.state_digest(), before);
    assert_eq!(
        w.with_participant_mut::<FluidParticipant, _>(0, |f| f.decouple(id)),
        Ok(false),
        "a body not coupled is not decoupled"
    );
}

#[test]
fn a_snapshot_does_not_cross_a_coupling_either_way() {
    // taken before the coupling, refused after it
    let (mut w, body) = wet_world();
    let uncoupled = w.snapshot_world();
    couple(&mut w, body).expect("access");
    let coupled = w.snapshot_world();
    assert!(w.restore_world(&uncoupled).is_err());
    // taken with the coupling, refused into the same world without it
    let (mut plain, _) = wet_world();
    assert!(plain.restore_world(&coupled).is_err());
    // and each restores into its own kind of world
    assert!(w.restore_world(&coupled).is_ok());
    assert!(plain.restore_world(&uncoupled).is_ok());
}

#[test]
fn a_participant_added_as_a_box_is_not_reachable_by_its_type() {
    let mut w = world();
    let i = w
        .add_participant(Box::new(Probe { ports: Vec::new() }))
        .expect("registered");
    assert_eq!(
        w.with_participant_mut::<Probe, _>(i, |_| ()),
        Err(ParticipantAccessError::WrongKind)
    );
    assert_eq!(w.fault(), None, "a refused access records nothing");
}

#[test]
fn boxed_and_typed_registrations_share_one_order() {
    let mut w = world();
    let probe = || Probe { ports: Vec::new() };
    let ruled = || Ruled(StepRule::FollowSubstep);
    let i0 = w.add_participant_typed(probe()).expect("0");
    let i1 = w.add_participant(Box::new(ruled())).expect("1");
    let i2 = w.add_participant(Box::new(probe())).expect("2");
    let i3 = w.add_participant_typed(ruled()).expect("3");
    assert_eq!([i0, i1, i2, i3], [0, 1, 2, 3]);
    assert_eq!(w.participant_kinds(), vec![PROBE, RULED, PROBE, RULED]);
    assert_eq!(w.with_participant_mut::<Probe, _>(0, |_| ()), Ok(()));
    assert_eq!(
        w.with_participant_mut::<Ruled, _>(1, |_| ()),
        Err(ParticipantAccessError::WrongKind),
        "boxed"
    );
    assert_eq!(
        w.with_participant_mut::<Probe, _>(2, |_| ()),
        Err(ParticipantAccessError::WrongKind),
        "boxed"
    );
    assert_eq!(w.with_participant_mut::<Ruled, _>(3, |_| ()), Ok(()));
    assert_eq!(
        w.with_participant_mut::<Probe, _>(3, |_| ()),
        Err(ParticipantAccessError::WrongKind),
        "typed, another type"
    );
}

#[test]
fn the_typed_registration_refuses_what_the_boxed_one_refuses() {
    // substeps 1 (`world`): a zero step, a fixed step of zero, more calls per
    // frame than substeps
    let refused = [
        (StepRule::PerFrame(0), RegisterError::NonPositiveStep),
        (
            StepRule::Fixed(Fix128::ZERO),
            RegisterError::NonPositiveStep,
        ),
        (
            StepRule::PerFrame(2),
            RegisterError::StepsPerFrameAboveSubsteps {
                steps: 2,
                substeps: 1,
            },
        ),
    ];
    for (rule, error) in refused {
        let mut typed = world();
        let mut boxed = world();
        assert_eq!(
            typed.add_participant_typed(Ruled(rule)),
            Err(error.clone()),
            "{rule:?}"
        );
        assert_eq!(
            boxed.add_participant(Box::new(Ruled(rule))),
            Err(error),
            "{rule:?}"
        );
        assert_eq!(
            typed.participant_count(),
            0,
            "{rule:?}: the world is unchanged"
        );
    }
}

#[test]
fn the_water_steps_to_the_same_bytes_registered_either_way() {
    // the way a participant is held must not move a byte of the state
    let run = |typed: bool| {
        let mut w = world();
        w.add_body(RigidBody::new(Vec3Fix::ZERO, Fix128::ONE));
        if typed {
            w.add_participant_typed(water()).expect("registered");
        } else {
            w.add_participant(Box::new(water())).expect("registered");
        }
        for _ in 0..10 {
            w.step(fx(1.0 / 60.0)).expect("step");
        }
        (w.state_digest(), w.snapshot_world(), w.participant_state(0))
    };
    let (typed, boxed) = (run(true), run(false));
    assert!(!typed.1.is_empty() && typed.2.as_ref().is_some_and(|s| !s.is_empty()));
    assert_eq!(typed, boxed);
}

/// A participant that does nothing, whose kind, step rule and semantics identifier a
/// closure can change
struct Shifty {
    kind: ParticipantKind,
    rule: StepRule,
    semantics: Option<[u8; 32]>,
}

impl Shifty {
    fn new() -> Self {
        Self {
            kind: PROBE,
            rule: StepRule::FollowSubstep,
            semantics: Some([7; 32]),
        }
    }
}

impl Participant for Shifty {
    fn kind(&self) -> ParticipantKind {
        self.kind
    }
    fn step_rule(&self) -> StepRule {
        self.rule
    }
    fn semantics_id(&self) -> Option<[u8; 32]> {
        self.semantics
    }
    fn ports(&self) -> &[Port] {
        &[]
    }
    fn substep(&mut self, _ctx: &mut SubstepCtx<'_>, _h: Fix128) -> Result<(), ParticipantFault> {
        Ok(())
    }
    fn observe(&self, _out: &mut ObservationSink) {}
    fn write_state(&self, _out: &mut Vec<u8>) {}
    fn check_state(&self, bytes: &[u8]) -> Result<(), StateError> {
        if bytes.is_empty() {
            Ok(())
        } else {
            Err(StateError::InvalidValue)
        }
    }
    fn read_state(&mut self, _bytes: &[u8]) {}
}

/// A named change a closure makes to a [`Shifty`]
type Change = (&'static str, fn(&mut Shifty));

/// Each of kind, step rule and semantics identifier, changed alone, is caught: the world
/// faults for that participant (under the kind it had) and refuses to step. Ports alone
/// are the test above.
#[test]
fn a_change_of_step_rule_semantics_or_kind_faults_the_world() {
    let changes: [Change; 4] = [
        ("step rule", |s| s.rule = StepRule::Subcycle),
        ("semantics id", |s| s.semantics = Some([8; 32])),
        ("semantics id dropped", |s| s.semantics = None),
        ("kind", |s| s.kind = RULED),
    ];
    for (what, change) in changes {
        let mut w = world();
        let i = w.add_participant_typed(Shifty::new()).expect("registered");
        assert_eq!(
            w.with_participant_mut::<Shifty, _>(i, |_| ()),
            Ok(()),
            "{what}"
        );
        assert_eq!(
            w.with_participant_mut::<Shifty, _>(i, change),
            Err(ParticipantAccessError::InvariantChanged),
            "{what}"
        );
        assert_eq!(
            w.fault(),
            Some(WorldFault::Participant {
                index: i,
                kind: PROBE,
                fault: ParticipantFault::InvalidState,
            }),
            "{what}"
        );
        assert!(
            w.step(fx(1.0 / 60.0)).is_err(),
            "{what}: the world refuses to step"
        );
    }
}

/// A closure that panics leaves the participant unchecked: the world records the panic
/// as its fault when the panic leaves `with_participant_mut`, and refuses to step and to
/// give access until the fault is cleared. A closure that returns faults nothing.
#[test]
fn a_panicking_closure_faults_the_world() {
    let mut w = world();
    let i = w.add_participant_typed(Shifty::new()).expect("registered");
    let caught = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        w.with_participant_mut::<Shifty, _>(i, |s| {
            s.rule = StepRule::Subcycle;
            panic!("half way through a change");
        })
    }));
    assert!(caught.is_err(), "the panic comes out to the caller");
    assert_eq!(w.fault(), Some(WorldFault::Panicked));
    assert!(w.step(fx(1.0 / 60.0)).is_err(), "the world refuses to step");
    assert_eq!(
        w.with_participant_mut::<Shifty, _>(i, |_| ()),
        Err(ParticipantAccessError::Faulted)
    );
    // and the guard is disarmed on the way out of a call that returns
    let mut ok = world();
    let j = ok.add_participant_typed(Shifty::new()).expect("registered");
    assert_eq!(ok.with_participant_mut::<Shifty, _>(j, |_| 3), Ok(3));
    assert_eq!(ok.fault(), None);
    assert!(ok.step(fx(1.0 / 60.0)).is_ok());
}
