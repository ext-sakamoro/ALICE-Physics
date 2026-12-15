//! A fluid's solids: a field with walls is refused when the solid is added
//! (`Fluid::with_body_in_frame`, `FluidParticipant::couple`: the density map
//! samples the distance over a box). Walls the field gains afterwards are
//! read at points (reach 0), so walls with no positive clearance are refused
//! at the start of a step (`Fluid::step`, nothing written) and at each
//! read of a solid's field, the contact and the normal that splits two
//! solids' density push (the solid is read no further that step, the step
//! finishes and returns the refusal).
//!
//! Author: Moroya Sakamoto

use alice_physics_core::fluid::{
    Fluid, FluidBodyRefusal, FluidConfig, FluidStepRefusal, MovingBodyRefusal,
};
use alice_physics_core::fluid_participant::{FluidParticipant, FluidParticipantError};
use alice_physics_core::math::{Fix128, QuatFix, Vec3Fix};
use alice_physics_core::sdf_collider::{SdfCollider, SdfField, WalledFieldRefusal};
use alice_physics_core::solver::{PhysicsWorld, RigidBody};
use alice_physics_core::world_participant::{ParticipantFault, WorldFault};
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::Arc;

/// No walls: a solid's density map refuses any field with walls when the
/// solid is added (it samples the distance over a box), so the solids of
/// these tests start without walls and the test gives them walls with no
/// clearance afterwards
const CLEAR: f32 = f32::INFINITY;

/// The floor `y = 0` with walls `clearance` from it (f32 bits, shared with
/// the test, which may lower it after the solid was added; `+inf` is no walls).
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

fn floor() -> (SdfCollider, Arc<AtomicU32>) {
    let clearance = Arc::new(AtomicU32::new(CLEAR.to_bits()));
    let c = SdfCollider::new_static(
        Box::new(Floor {
            clearance: Arc::clone(&clearance),
        }),
        Vec3Fix::ZERO,
        QuatFix::IDENTITY,
    )
    .expect("no walls");
    (c, clearance)
}

fn lower(clearance: &AtomicU32) {
    clearance.store(0.0_f32.to_bits(), Ordering::SeqCst);
}

const NO_CLEARANCE: WalledFieldRefusal = WalledFieldRefusal::NoClearance { clearance: 0.0 };

/// The refusal of the density map for a field with walls (any clearance)
const WALLED_MAP: WalledFieldRefusal = WalledFieldRefusal::Walled { clearance: 0.0 };

fn v(x: f64, y: f64, z: f64) -> Vec3Fix {
    Vec3Fix::new(
        Fix128::from_f64(x),
        Fix128::from_f64(y),
        Fix128::from_f64(z),
    )
}

/// The box the solid's density map covers
fn reach() -> (Vec3Fix, Vec3Fix) {
    (v(-0.3, -0.3, -0.3), v(0.3, 0.3, 0.3))
}

/// Water just above the floor, falling onto it: every centre crosses `y = 0`
/// within the first step, so the contact acts on each of them
fn falling_water() -> Fluid {
    let mut points = Vec::new();
    for i in 0..3 {
        for k in 0..3 {
            points.push(v(
                -0.05 + 0.05 * f64::from(i),
                0.005,
                -0.05 + 0.05 * f64::from(k),
            ));
        }
    }
    let mut f = Fluid::new(points, FluidConfig::default());
    for vel in &mut f.velocities {
        *vel = v(0.0, -2.0, 0.0);
    }
    f
}

fn dt() -> Fix128 {
    Fix128::from_ratio(1, 60)
}

fn state(f: &Fluid) -> (Vec<Vec3Fix>, Vec<Vec3Fix>, Vec<Fix128>) {
    (
        f.positions.clone(),
        f.velocities.clone(),
        f.densities.clone(),
    )
}

/// oracle (refusal at add): a moving solid whose field gained walls before
/// it was added is refused with the density map's refusal, and nothing is
/// added
#[test]
fn a_moving_solid_without_clearance_is_refused_when_it_is_added() {
    let (lo, hi) = reach();
    let (solid, clearance) = floor();
    lower(&clearance);
    let mut f = falling_water();
    assert_eq!(
        f.add_body_in_frame(solid, lo, hi),
        Err(MovingBodyRefusal::Walled(WALLED_MAP))
    );
    assert_eq!(f.body_count(), 0);
}

/// oracle (refusal at couple): the participant names the wall refusal as its
/// own error (not the pose refusal), and couples nothing
#[test]
fn coupling_a_solid_without_clearance_is_refused_as_walled() {
    let (lo, hi) = reach();
    let (solid, clearance) = floor();
    lower(&clearance);
    let mut resident = FluidParticipant::new(falling_water()).expect("resident");
    assert_eq!(
        resident.couple(7, solid, lo, hi),
        Err(FluidParticipantError::Walled(WALLED_MAP))
    );
    assert!(resident.coupled().is_empty());
}

/// oracle (refusal at the step's start): walls with no clearance given to a
/// solid after it was added are refused by the next step, naming the solid,
/// with nothing written; static and moving solids alike
#[test]
fn a_clearance_lowered_after_add_is_refused_at_the_start_of_the_step() {
    let (lo, hi) = reach();
    for moving in [false, true] {
        let (solid, clearance) = floor();
        let (other, _) = floor();
        let mut f = if moving {
            falling_water()
                .with_body_in_frame(other, lo, hi)
                .expect("no walls")
                .with_body_in_frame(solid, lo, hi)
                .expect("no walls")
        } else {
            falling_water()
                .with_sdf_body(other, lo, hi)
                .expect("no walls")
                .with_sdf_body(solid, lo, hi)
                .expect("no walls")
        };
        lower(&clearance);
        let before = state(&f);
        assert_eq!(
            f.check_solids_refusal(),
            Err(FluidBodyRefusal {
                body: 1,
                refusal: NO_CLEARANCE
            }),
            "moving {moving}"
        );
        assert_eq!(
            f.step(dt()),
            Err(FluidStepRefusal::Body(FluidBodyRefusal {
                body: 1,
                refusal: NO_CLEARANCE
            })),
            "moving {moving}"
        );
        assert!(state(&f) == before, "moving {moving}: nothing written");
    }
}

/// When the floor changes: at a read of the step's first contact
#[derive(Clone, Copy, Debug, PartialEq)]
enum When {
    /// Its distance read, so its normal is the first read refused
    Distance,
    /// Its normal read, so it is taken and the next contact is refused
    Normal,
}

/// The floor whose field changes after it was added: once `armed`, the read
/// `when` of the step's first contact either lowers its clearance to zero
/// (`lowers`, so every later read is refused) or, in the reference, moves the
/// floor far away (every later distance is 1000, no contact). The reference
/// of a change at the distance read is far away from that read on: a contact
/// whose normal is refused is not taken.
struct Changing {
    when: When,
    armed: Arc<AtomicBool>,
    changed: AtomicBool,
    lowers: bool,
    clearance: AtomicU32,
}

impl Changing {
    /// The change, once, at the read `at` of an armed field
    fn read(&self, at: When) {
        if self.armed.load(Ordering::SeqCst)
            && at == self.when
            && !self.changed.swap(true, Ordering::SeqCst)
            && self.lowers
        {
            self.clearance.store(0.0_f32.to_bits(), Ordering::SeqCst);
        }
    }
}

impl SdfField for Changing {
    fn distance(&self, _x: f32, y: f32, _z: f32) -> f32 {
        self.read(When::Distance);
        if !self.lowers && self.changed.load(Ordering::SeqCst) {
            1000.0
        } else {
            y
        }
    }
    fn normal(&self, _x: f32, _y: f32, _z: f32) -> (f32, f32, f32) {
        self.read(When::Normal);
        (0.0, 1.0, 0.0)
    }
    fn wall_clearance(&self) -> f32 {
        f32::from_bits(self.clearance.load(Ordering::SeqCst))
    }
}

fn changing_water(when: When, lowers: bool) -> (Fluid, Arc<AtomicBool>) {
    let (lo, hi) = reach();
    let armed = Arc::new(AtomicBool::new(false));
    let solid = SdfCollider::new_static(
        Box::new(Changing {
            when,
            armed: Arc::clone(&armed),
            changed: AtomicBool::new(false),
            lowers,
            clearance: AtomicU32::new(CLEAR.to_bits()),
        }),
        Vec3Fix::ZERO,
        QuatFix::IDENTITY,
    )
    .expect("no walls");
    let f = falling_water()
        .with_sdf_body(solid, lo, hi)
        .expect("no walls");
    (f, armed)
}

/// oracle (refusal at a read): the field gains walls with no clearance at the
/// distance or at the normal read of the step's first contact. The step
/// finishes and returns the refusal, and its state equals, bit for bit, the
/// step of a solid that takes no contact from the refused read on (the
/// reference field answers 1000 from then on): none at all when the first
/// normal is refused, the first one alone when the read after it is. Without
/// the change the floor's contacts move the water: the references are not the
/// plain step, nor each other.
#[test]
fn a_clearance_lowered_during_the_step_stops_that_solids_contact_and_the_step_finishes() {
    let (mut plain, _) = changing_water(When::Normal, false);
    plain.step(dt()).expect("never armed");
    let mut seen = vec![state(&plain)];
    for when in [When::Distance, When::Normal] {
        let (mut refused, armed) = changing_water(when, true);
        armed.store(true, Ordering::SeqCst);
        assert_eq!(
            refused.step(dt()),
            Err(FluidStepRefusal::Body(FluidBodyRefusal {
                body: 0,
                refusal: NO_CLEARANCE
            })),
            "{when:?}"
        );

        let (mut reference, armed) = changing_water(when, false);
        armed.store(true, Ordering::SeqCst);
        reference
            .step(dt())
            .expect("the reference keeps its clearance");
        assert!(state(&refused) == state(&reference), "{when:?}");
        assert!(!seen.contains(&state(&reference)), "{when:?}: it acts");
        seen.push(state(&reference));
    }
}

/// oracle (participant): a coupled solid given walls with no clearance faults
/// the resident with `ParticipantFault::Walled` at the start of the substep,
/// and the resident's state (water, ledger, step count) is unchanged
#[test]
fn a_coupled_solid_without_clearance_faults_the_resident_before_any_write() {
    let (lo, hi) = reach();
    let mut world = PhysicsWorld::new(alice_physics_core::solver::SolverConfig {
        substeps: 1,
        ..Default::default()
    });
    let body = world.add_body(RigidBody::new(v(0.0, 0.5, 0.0), Fix128::ONE));
    let (solid, clearance) = floor();
    let mut resident = FluidParticipant::new(falling_water()).expect("resident");
    resident
        .couple(world.body_stable_id(body).expect("id"), solid, lo, hi)
        .expect("coupled");
    world
        .add_participant(Box::new(resident))
        .expect("registered");
    lower(&clearance);
    let before = world.participant_state(0).expect("registered");
    assert!(world.step(dt()).is_err());
    match world.fault() {
        Some(WorldFault::Participant { fault, .. }) => assert_eq!(fault, ParticipantFault::Walled),
        other => panic!("unexpected {other:?}"),
    }
    assert!(world.participant_state(0).expect("registered") == before);
}

/// oracle (participant, refusal at a read): the coupled solid's field gains
/// walls with no clearance during the water's step. The resident finishes its substep
/// (the step count moves on) and faults with `ParticipantFault::Walled`
#[test]
fn a_coupled_solid_refused_at_a_read_faults_the_resident_after_its_substep() {
    let (lo, hi) = reach();
    let mut world = PhysicsWorld::new(alice_physics_core::solver::SolverConfig {
        substeps: 1,
        ..Default::default()
    });
    let body = world.add_body(RigidBody::new_static(Vec3Fix::ZERO));
    let armed = Arc::new(AtomicBool::new(false));
    let solid = SdfCollider::new_static(
        Box::new(Changing {
            when: When::Distance,
            armed: Arc::clone(&armed),
            changed: AtomicBool::new(false),
            lowers: true,
            clearance: AtomicU32::new(CLEAR.to_bits()),
        }),
        Vec3Fix::ZERO,
        QuatFix::IDENTITY,
    )
    .expect("no walls");
    let mut resident = FluidParticipant::new(falling_water()).expect("resident");
    resident
        .couple(world.body_stable_id(body).expect("id"), solid, lo, hi)
        .expect("coupled");
    world
        .add_participant(Box::new(resident))
        .expect("registered");
    armed.store(true, Ordering::SeqCst);
    let before = world.participant_state(0).expect("registered");
    assert!(world.step(dt()).is_err());
    match world.fault() {
        Some(WorldFault::Participant { fault, .. }) => assert_eq!(fault, ParticipantFault::Walled),
        other => panic!("unexpected {other:?}"),
    }
    assert!(
        world.participant_state(0).expect("registered") != before,
        "the substep finished"
    );
}

/// oracle (refusal at add, positive clearance): the density map samples the
/// distance over a box, so a field with walls is refused whatever its
/// clearance (here 0.25, which a point read would accept), static and moving
/// solids alike, and nothing is added
#[test]
fn a_solid_with_walls_is_refused_when_added_even_with_a_positive_clearance() {
    let (lo, hi) = reach();
    let positive = WalledFieldRefusal::Walled { clearance: 0.25 };
    let (solid, clearance) = floor();
    clearance.store(0.25_f32.to_bits(), Ordering::SeqCst);
    let mut f = falling_water();
    assert_eq!(
        f.add_body_in_frame(solid, lo, hi),
        Err(MovingBodyRefusal::Walled(positive))
    );
    assert_eq!(f.body_count(), 0);
    let (solid, clearance) = floor();
    clearance.store(0.25_f32.to_bits(), Ordering::SeqCst);
    assert_eq!(
        falling_water().with_sdf_body(solid, lo, hi).err(),
        Some(positive)
    );
}

/// A wall beside the water whose distance rises along `(1, 0.25, 0)` (zero
/// at `x + 0.25 y = -0.07`) while its normal reads `+x`: the density map
/// samples the distance, so the wall's push is not along the normal it
/// reports, and sharing a particle's push by the normals moves it (a split
/// that only returned each solid's own push could not be seen). Once `armed`,
/// its first normal read (where the floor and the wall share a particle's
/// density push) either lowers its clearance to zero (`lowers`, so every
/// later read of the wall is refused) or, in the reference, makes the wall
/// one the step no longer reads: later normals are the floor's own `+y`
/// (parallel normals: the pair is not split, each solid keeps its push) and
/// later distances are 1000 (no contact).
struct SideWall {
    armed: Arc<AtomicBool>,
    read: AtomicBool,
    lowers: bool,
    clearance: AtomicU32,
}

impl SdfField for SideWall {
    fn distance(&self, x: f32, y: f32, _z: f32) -> f32 {
        if self.armed.load(Ordering::SeqCst) && self.read.load(Ordering::SeqCst) && !self.lowers {
            return 1000.0;
        }
        x + 0.25 * y + 0.07
    }
    fn normal(&self, _x: f32, _y: f32, _z: f32) -> (f32, f32, f32) {
        if !self.armed.load(Ordering::SeqCst) {
            return (1.0, 0.0, 0.0);
        }
        if !self.read.swap(true, Ordering::SeqCst) {
            if self.lowers {
                self.clearance.store(0.0_f32.to_bits(), Ordering::SeqCst);
            }
            return (1.0, 0.0, 0.0);
        }
        if self.lowers {
            (1.0, 0.0, 0.0)
        } else {
            (0.0, 1.0, 0.0)
        }
    }
    fn wall_clearance(&self) -> f32 {
        f32::from_bits(self.clearance.load(Ordering::SeqCst))
    }
}

/// The falling water between the floor (solid 0) and the side wall (solid 1)
fn cornered_water(lowers: bool) -> (Fluid, Arc<AtomicBool>) {
    let (lo, hi) = reach();
    let armed = Arc::new(AtomicBool::new(false));
    let (floor, _) = floor();
    let wall = SdfCollider::new_static(
        Box::new(SideWall {
            armed: Arc::clone(&armed),
            read: AtomicBool::new(false),
            lowers,
            clearance: AtomicU32::new(CLEAR.to_bits()),
        }),
        Vec3Fix::ZERO,
        QuatFix::IDENTITY,
    )
    .expect("no walls");
    let f = falling_water()
        .with_sdf_body(floor, lo, hi)
        .expect("no walls")
        .with_sdf_body(wall, lo, hi)
        .expect("no walls");
    (f, armed)
}

/// The water's state and what each solid took of it: a split attributes the
/// density push between the two solids, which the solids' forces and
/// impulses carry (the water's own correction is their sum either way)
fn shared(f: &Fluid) -> SharedState {
    (
        state(f),
        f.body_forces().to_vec(),
        f.body_impulses().to_vec(),
    )
}

type SharedState = (
    (Vec<Vec3Fix>, Vec<Vec3Fix>, Vec<Fix128>),
    Vec<Vec3Fix>,
    Vec<Vec3Fix>,
);

/// oracle (refusal at the split read): two solids near the water, the side
/// wall's field gains walls with no clearance at its first normal read, the
/// read that shares a particle's density push between the floor and the
/// wall. The step finishes and returns the wall's refusal, and its state and
/// the solids' forces and impulses equal, bit for bit, the step of a wall that
/// is read no further after that read (no split, no contact). Without the change the step differs from the
/// reference (the wall's split and contact act after the first read).
#[test]
fn a_clearance_lowered_at_a_split_read_stops_that_solids_reads_and_the_step_finishes() {
    let (mut refused, armed) = cornered_water(true);
    armed.store(true, Ordering::SeqCst);
    assert_eq!(
        refused.step(dt()),
        Err(FluidStepRefusal::Body(FluidBodyRefusal {
            body: 1,
            refusal: NO_CLEARANCE
        }))
    );

    let (mut reference, armed) = cornered_water(false);
    armed.store(true, Ordering::SeqCst);
    reference
        .step(dt())
        .expect("the reference keeps its clearance");
    assert!(shared(&refused) == shared(&reference));

    let (mut plain, _) = cornered_water(false);
    plain.step(dt()).expect("never armed");
    assert!(
        shared(&plain) != shared(&reference),
        "the wall's split and contact act after its first normal read"
    );
}
