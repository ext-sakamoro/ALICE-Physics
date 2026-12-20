//! Scoped mutable access to a registered participant
//! (`PhysicsWorld::with_participant_mut`): the errors, the invariant check
//! after the closure, and the water coupled to a body after it was registered.

use alice_physics_core::fluid::{Fluid, FluidConfig};
use alice_physics_core::fluid_participant::FluidParticipant;
use alice_physics_core::math::{Fix128, Vec3Fix};
use alice_physics_core::solver::{PhysicsWorld, RigidBody, SolverConfig};
use alice_physics_core::world_participant::{
    ObservationSink, Participant, ParticipantAccessError, ParticipantFault, ParticipantKind, Port,
    PortId, StateError, SubstepCtx, WorldFault,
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
    fn as_any_mut(&mut self) -> Option<&mut dyn core::any::Any> {
        Some(self)
    }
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
    w.add_participant(Box::new(water())).expect("registered");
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
        .add_participant(Box::new(Probe { ports: Vec::new() }))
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
