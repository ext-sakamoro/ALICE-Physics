//! Oracles for `nbody::NBodyParticipant`: direct-sum gravity among the
//! world's bodies, run inside the world's substeps through the participant
//! contract.
//!
//! What is pinned, and against what:
//!
//! * the staged forces of one substep against Newton's third law (they sum
//!   to exactly zero) and against `DirectSum::accelerations` /
//!   `DirectSum::potential_energy` on the same positions;
//! * the motion of a circular pair against the closed form of symplectic
//!   Euler with the substep width `h`: the orbit becomes an ellipse of
//!   eccentricity `h/2`, so the separation swings `±d·h/2` (first order in
//!   the substep width, for both backends);
//! * the angular momentum (conserved exactly by symplectic Euler under a
//!   central force, so only rounding is left), the linear momentum (the
//!   staged forces cancel, so only rounding is left) and the energy (bounded,
//!   no drift over ten orbits);
//! * the world side of the contract: static and kinematic bodies are left
//!   out, a slow attraction wakes sleeping bodies, snapshot and fork are bit
//!   identical, a snapshot of another law is refused, an out-of-range force
//!   is a fault that leaves the participant unchanged, the law identifier
//!   names the participant, and a digest of the stepped world is pinned.

use alice_physics_core::nbody::{
    kinetic_energy, total_momentum, DirectSum, NBodyError, NBodyMember, NBodyParticipant,
    NBODY_OBS_BODIES, NBODY_OBS_POTENTIAL, NBODY_PARTICIPANT_KIND,
};
use alice_physics_core::world_participant::{
    ForceAccumulator, ObservationSink, Observed, Participant, ParticipantFault, ParticipantKind,
    StateError, SubstepCtx, WorldFault,
};
use alice_physics_core::{
    BodyType, Fix128, PhysicsConfig, PhysicsWorld, RigidBody, SolverBackend, Vec3Fix,
    WorldSnapshotError, PHYSICS_SEMANTICS_ID,
};
use core::f64::consts::PI;
use sha2::{Digest, Sha256};

fn fx(x: f64) -> Fix128 {
    Fix128::from_f64(x)
}

fn f64_of(x: Fix128) -> f64 {
    if x.is_negative() {
        -(-x).to_f64()
    } else {
        x.to_f64()
    }
}

fn v3(v: Vec3Fix) -> [f64; 3] {
    [f64_of(v.x), f64_of(v.y), f64_of(v.z)]
}

fn norm(a: [f64; 3]) -> f64 {
    (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt()
}

fn law(g: f64, eps: f64) -> DirectSum {
    DirectSum::new(fx(g), fx(eps)).expect("law")
}

fn resident(g: f64, eps: f64) -> Box<NBodyParticipant> {
    Box::new(NBodyParticipant::new(law(g, eps)))
}

/// A world with no gravity, no damping and no sleep for orbits.
fn empty_world(substeps: usize, backend: SolverBackend) -> PhysicsWorld {
    let config = PhysicsConfig {
        gravity: Vec3Fix::ZERO,
        damping_rate: Fix128::ZERO,
        substeps,
        ..PhysicsConfig::default()
    };
    let mut world = PhysicsWorld::new(config);
    world.config.solver_backend = backend;
    world
}

/// Two bodies of mass `1/2` at `(±1/2, 0, 0)` moving at `(0, ±1/2, 0)` with
/// `G = 1`: a circular orbit of separation `d = 1`, angular rate `ω = 1`,
/// period `2π`.
fn circular_pair(substeps: usize, backend: SolverBackend) -> PhysicsWorld {
    let half = Fix128::from_ratio(1, 2);
    let mut world = empty_world(substeps, backend);
    for s in [Fix128::ONE, -Fix128::ONE] {
        let mut b =
            RigidBody::new_dynamic(Vec3Fix::new(half * s, Fix128::ZERO, Fix128::ZERO), half);
        b.velocity = Vec3Fix::new(Fix128::ZERO, half * s, Fix128::ZERO);
        world.add_body(b);
    }
    world.add_participant(resident(1.0, 0.0)).expect("register");
    world
}

/// A hierarchical three-body scene with unequal masses (`4`, `1`, `1/2`:
/// their inverses are exact): a body of mass 1 on a near-circular orbit of
/// radius 2 and one of mass 1/2 at radius 5 around a body of mass 4, the
/// latter moving so that the total momentum is zero. The two light bodies
/// perturb each other but never come close (periods about 9 and 35).
fn three_bodies(substeps: usize, backend: SolverBackend) -> PhysicsWorld {
    let mut world = empty_world(substeps, backend);
    let (v1, v2) = (2.0_f64.sqrt(), (4.0_f64 / 5.0).sqrt());
    let spec = [
        (
            4.0,
            [0.0, 0.0, 0.0],
            [0.0, -(v1 - 0.5 * v2) / 4.0, -0.05 / 4.0],
        ),
        (1.0, [2.0, 0.0, 0.0], [0.0, v1, 0.05]),
        (0.5, [-5.0, 0.0, 0.0], [0.0, -v2, 0.0]),
    ];
    for (m, p, v) in spec {
        let mut b = RigidBody::new_dynamic(Vec3Fix::new(fx(p[0]), fx(p[1]), fx(p[2])), fx(m));
        b.velocity = Vec3Fix::new(fx(v[0]), fx(v[1]), fx(v[2]));
        world.add_body(b);
    }
    world.add_participant(resident(1.0, 0.0)).expect("register");
    world
}

fn dynamic_state(world: &PhysicsWorld) -> (Vec<Vec3Fix>, Vec<Vec3Fix>, Vec<Fix128>) {
    let mut pos = Vec::new();
    let mut vel = Vec::new();
    let mut mass = Vec::new();
    for b in &world.bodies {
        if b.body_type == BodyType::Dynamic {
            pos.push(b.position);
            vel.push(b.velocity);
            mass.push(Fix128::ONE / b.inv_mass);
        }
    }
    (pos, vel, mass)
}

fn observed(world: &PhysicsWorld, index: usize) -> Vec<(u32, Fix128)> {
    match world.observe_participant(index).expect("participant") {
        Observed::Exact(sink) => sink.values().to_vec(),
        Observed::Undecided => panic!("participant observation undecided"),
    }
}

/// `(potential, body count)` a participant observes.
fn seen(p: &NBodyParticipant) -> (Fix128, Fix128) {
    let mut sink = ObservationSink::new();
    p.observe(&mut sink);
    let v = sink.values();
    assert_eq!(v.len(), 2);
    assert_eq!((v[0].0, v[1].0), (NBODY_OBS_POTENTIAL, NBODY_OBS_BODIES));
    (v[0].1, v[1].1)
}

/// oracle (Newton's third law, one substep): for three dynamic bodies of
/// masses 1, 2, 4 and a static body, the staged forces sum to exactly zero,
/// the static body gets none, each force equals `mᵢ·aᵢ` of
/// `DirectSum::accelerations` to `1e-15` relative, and the observed
/// potential is bit for bit `DirectSum::potential_energy` (the masses are
/// read back from `inv_mass` exactly because their inverses are exact).
#[test]
fn staged_forces_are_equal_and_opposite_and_match_the_direct_sum() {
    let mut bodies = Vec::new();
    let spec = [
        (1.0, [2.0, 0.0, 0.0]),
        (2.0, [-1.0, 0.5, 0.0]),
        (4.0, [0.0, -0.25, 0.5]),
    ];
    for (m, p) in spec {
        bodies.push(RigidBody::new_dynamic(
            Vec3Fix::new(fx(p[0]), fx(p[1]), fx(p[2])),
            fx(m),
        ));
    }
    bodies.insert(
        1,
        RigidBody::new_static(Vec3Fix::new(fx(0.5), fx(0.5), fx(0.5))),
    );
    let mut p = NBodyParticipant::new(law(1.5, 0.0));
    let mut acc = ForceAccumulator::new(bodies.len());
    {
        let mut ctx =
            SubstepCtx::new(&bodies, &mut acc, 0, 1, Fix128::from_ratio(1, 64)).expect("ctx");
        p.substep(&mut ctx, Fix128::from_ratio(1, 64))
            .expect("substep");
    }
    let mut sum = Vec3Fix::ZERO;
    for i in 0..bodies.len() {
        sum = sum + acc.force(i).expect("slot");
        assert_eq!(acc.torque(i), Some(Vec3Fix::ZERO), "no torque on body {i}");
    }
    assert_eq!(sum, Vec3Fix::ZERO, "staged forces must cancel exactly");
    assert_eq!(
        acc.force(1),
        Some(Vec3Fix::ZERO),
        "static body takes no force"
    );

    let dynamic = [0usize, 2, 3];
    let pos: Vec<Vec3Fix> = dynamic.iter().map(|&i| bodies[i].position).collect();
    let mass: Vec<Fix128> = spec.iter().map(|s| fx(s.0)).collect();
    let mut a = Vec::new();
    law(1.5, 0.0)
        .accelerations(&pos, &mass, &mut a)
        .expect("accelerations");
    for (k, &i) in dynamic.iter().enumerate() {
        let f = v3(acc.force(i).expect("slot"));
        let want = v3(a[k]);
        let m = spec[k].0;
        for c in 0..3 {
            let w = m * want[c];
            assert!(
                (f[c] - w).abs() <= 1e-15 * (1.0 + w.abs()),
                "body {i} component {c}: force {} vs m·a {w}",
                f[c]
            );
        }
    }
    assert_eq!(
        seen(&p),
        (
            law(1.5, 0.0)
                .potential_energy(&pos, &mass)
                .expect("potential"),
            Fix128::from_int(3)
        ),
        "observed potential is the direct sum's"
    );
}

/// Separation extremes of the circular pair over one period of `frames`
/// frames.
fn swing(substeps: usize, frames: i64, backend: SolverBackend) -> (f64, f64) {
    let dt = Fix128::TWO_PI / Fix128::from_int(frames);
    let mut world = circular_pair(substeps, backend);
    let (mut rmax, mut rmin) = (1.0_f64, 1.0_f64);
    for _ in 0..frames {
        world.step(dt).expect("step");
        let r = norm(v3(world.bodies[0].position - world.bodies[1].position));
        rmax = rmax.max(r);
        rmin = rmin.min(r);
    }
    (rmax - 1.0, 1.0 - rmin)
}

/// oracle (closed form, symplectic Euler): kick then drift with width `h`
/// starts the circular pair with the extra radial velocity `ω²d·h/2`, which
/// is an ellipse of eccentricity `e = h/2`: the separation swings `±d·h/2`.
/// Inside the world the width is the substep `h = dt/s`, so the swing is
/// asserted to 5 % of `h/2` for `s = 1` and `s = 4` (measured 1.6 % and
/// 0.4 %: the next term is `O(h)` relative; the frame-head kick of
/// `DirectSum::kick_bodies` keeps `dt/2` whatever `s`, see
/// `analytic_nbody::frame_head_kick_is_first_order`). Both backends (TGS
/// divides the frame with `1/s` rounded to `f32`, exact for `s = 1, 4`).
#[test]
fn swing_is_half_the_substep_width() {
    for backend in [SolverBackend::Xpbd, SolverBackend::Tgs] {
        for substeps in [1usize, 4] {
            let frames = 400_i64;
            let h = 2.0 * PI / (frames as f64 * substeps as f64);
            let (up, down) = swing(substeps, frames, backend);
            for (name, dev) in [("max |d| − 1", up), ("1 − min |d|", down)] {
                assert!(
                    (dev / (h / 2.0) - 1.0).abs() < 0.05,
                    "{backend:?} s={substeps}: {name} = {dev:e}, h/2 = {:e}",
                    h / 2.0
                );
            }
        }
    }
}

/// `L = Σ m·x×v` in `f64`.
fn angular_momentum(pos: &[Vec3Fix], vel: &[Vec3Fix], mass: &[Fix128]) -> [f64; 3] {
    let mut l = [0.0; 3];
    for ((p, v), m) in pos.iter().zip(vel).zip(mass) {
        let (p, v, m) = (v3(*p), v3(*v), f64_of(*m));
        l[0] += m * (p[1] * v[2] - p[2] * v[1]);
        l[1] += m * (p[2] * v[0] - p[0] * v[2]);
        l[2] += m * (p[0] * v[1] - p[1] * v[0]);
    }
    l
}

fn energy(world: &PhysicsWorld) -> f64 {
    let (pos, vel, mass) = dynamic_state(world);
    f64_of(kinetic_energy(&vel, &mass).expect("ke"))
        + f64_of(law(1.0, 0.0).potential_energy(&pos, &mass).expect("pe"))
}

/// oracle (conservation): over 100 time units of the three-body scene
/// (`dt = 1/64`, 4 substeps, 6400 frames, about 11 inner orbits):
///
/// * symplectic Euler under a central pair force keeps `Σ m·x×v` exactly in
///   exact arithmetic (the kick is parallel to each pair's separation, the
///   drift is parallel to the velocity), so only the rounding of `F·h/m`
///   and `x + v·h` is left: `< 2e-14` (each of the `25 600` substeps
///   truncates a velocity by `≤ 2⁻⁶³` and a position by `≤ 2⁻⁶⁴`, times
///   masses `≤ 4`, lever arms `≤ 5` and speeds `≤ 1.5`: a linear worst case
///   of `≈ 1.4·10⁻¹⁴` for the largest term, so the assertion sits above
///   it; measured `9·10⁻¹⁶`);
/// * the staged forces cancel exactly, so `Σ m·v` changes only by the
///   truncation of `F·inv_mass·h`: `≤ m·2⁻⁶³` per body and substep, `Σ m =
///   5.5`, so `≤ 1.5·10⁻¹⁴` over the run (asserted `< 2e-14`, measured
///   `3.8·10⁻¹⁵`);
/// * the energy error of a symplectic scheme stays bounded: its largest
///   excursion in the last 640 frames is within 1.5 times that of the first
///   640 frames (measured 1.16) and below `h = 1/256` (measured `3·10⁻⁴`):
///   no secular drift.
#[test]
fn momenta_are_conserved_and_energy_is_bounded() {
    let mut world = three_bodies(4, SolverBackend::Xpbd);
    let dt = Fix128::from_ratio(1, 64);
    let (pos, vel, mass) = dynamic_state(&world);
    let l0 = angular_momentum(&pos, &vel, &mass);
    let p0 = v3(total_momentum(&vel, &mass).expect("p"));
    let e0 = energy(&world);
    let (mut first, mut last) = (0.0_f64, 0.0_f64);
    let frames = 6400;
    for n in 0..frames {
        world.step(dt).expect("step");
        let de = (energy(&world) - e0).abs();
        if n < frames / 10 {
            first = first.max(de);
        } else if n >= frames - frames / 10 {
            last = last.max(de);
        }
    }
    let (pos, vel, mass) = dynamic_state(&world);
    let l1 = angular_momentum(&pos, &vel, &mass);
    let p1 = v3(total_momentum(&vel, &mass).expect("p"));
    for c in 0..3 {
        assert!(
            (l1[c] - l0[c]).abs() < 2e-14,
            "L[{c}] {} vs {}",
            l1[c],
            l0[c]
        );
        assert!(
            (p1[c] - p0[c]).abs() < 2e-14,
            "P[{c}] {} vs {}",
            p1[c],
            p0[c]
        );
    }
    assert!(first > 0.0, "the scene must actually exchange energy");
    assert!(
        last <= 1.5 * first,
        "energy drift: first {first:e}, last {last:e}"
    );
    assert!(last < 1.0 / 256.0, "energy error {last:e}");
}

/// oracle (who takes part): a lone dynamic body next to a static and a
/// kinematic body feels nothing and the participant reports one body (the
/// static and kinematic bodies have no finite mass, as in
/// `DirectSum::kick_bodies`).
#[test]
fn static_and_kinematic_bodies_neither_feel_nor_exert() {
    let mut world = empty_world(4, SolverBackend::Xpbd);
    world.add_body(RigidBody::new_static(Vec3Fix::new(
        fx(1.0),
        Fix128::ZERO,
        Fix128::ZERO,
    )));
    let mut kin =
        RigidBody::new_dynamic(Vec3Fix::new(fx(-1.0), Fix128::ZERO, Fix128::ZERO), fx(1.0));
    // the body type alone must exclude it: its `inv_mass` stays finite
    kin.body_type = BodyType::Kinematic;
    world.add_body(kin);
    world.add_body(RigidBody::new_dynamic(Vec3Fix::ZERO, fx(1.0)));
    world.add_participant(resident(1.0, 0.0)).expect("register");
    for _ in 0..30 {
        world.step(Fix128::from_ratio(1, 60)).expect("step");
    }
    assert_eq!(world.bodies[2].position, Vec3Fix::ZERO);
    assert_eq!(world.bodies[2].velocity, Vec3Fix::ZERO);
    let obs = observed(&world, 0);
    assert_eq!(obs[1], (NBODY_OBS_BODIES, Fix128::ONE));
    assert_eq!(obs[0], (NBODY_OBS_POTENTIAL, Fix128::ZERO));
}

/// oracle (sleep): two bodies released from rest with `G = 10⁻⁴`, masses 1
/// and separation 2 attract with `a = G·m/d² = 2.5·10⁻⁵`, slower than the
/// default sleep threshold, so a world without the attraction puts them to
/// sleep after 60 frames. The participant's force is non-zero, the world
/// wakes them, and after 240 frames (4 s) each has moved toward the other by
/// `a·t²/2 = 2·10⁻⁴` to 2 % (the separation shrinks by `4·10⁻⁸` relative,
/// so the acceleration is constant to well within that; measured 0.7 % off
/// the per-frame model, which kicks once per frame where the world kicks
/// per substep). The world's sleep flag is not asserted: at a frame end it
/// may report a body put to sleep that the next substep's force wakes; the
/// displacement is what shows the attraction acted.
#[test]
fn a_slow_attraction_keeps_bodies_awake() {
    let mut world = PhysicsWorld::new(PhysicsConfig {
        gravity: Vec3Fix::ZERO,
        ..PhysicsConfig::default()
    });
    world.add_body(RigidBody::new_dynamic(
        Vec3Fix::new(-Fix128::ONE, Fix128::ZERO, Fix128::ZERO),
        Fix128::ONE,
    ));
    world.add_body(RigidBody::new_dynamic(
        Vec3Fix::new(Fix128::ONE, Fix128::ZERO, Fix128::ZERO),
        Fix128::ONE,
    ));
    world
        .add_participant(resident(1e-4, 0.0))
        .expect("register");
    let dt = Fix128::from_ratio(1, 60);
    let frames = 240;
    for _ in 0..frames {
        world.step(dt).expect("step");
    }
    let t = f64::from(frames) / 60.0;
    let want = 2.5e-5 * t * t / 2.0;
    let damping = f64_of((-(PhysicsConfig::default().damping_rate / Fix128::from_int(60))).exp());
    let moved = f64_of(world.bodies[0].position.x) + 1.0;
    // the default frame damping scales the velocity each frame; with it the
    // displacement is the damped sum, computed here the same way
    let mut v = 0.0_f64;
    let mut x = 0.0_f64;
    for _ in 0..frames {
        v += 2.5e-5 / 60.0;
        x += v / 60.0;
        v *= damping;
    }
    assert!(moved > 0.0, "body 0 must move toward body 1");
    assert!(
        (moved / x - 1.0).abs() < 0.02,
        "moved {moved:e}, damped closed form {x:e} (undamped {want:e})"
    );
}

/// oracle (snapshot): a world forked from a snapshot taken after 50 frames
/// and stepped 100 more is bit for bit the original (blob and participant
/// payload); a world whose participant has another `G` refuses the
/// snapshot without changing, as does a world with no participant.
#[test]
fn snapshot_fork_is_bit_identical_and_another_law_is_refused() {
    let dt = Fix128::from_ratio(1, 64);
    let mut a = three_bodies(4, SolverBackend::Xpbd);
    for _ in 0..50 {
        a.step(dt).expect("step");
    }
    let snap = a.snapshot_world();
    let mut b = three_bodies(4, SolverBackend::Xpbd);
    b.restore_world(&snap).expect("restore");
    assert_eq!(b.snapshot_world(), snap);
    // the payload carries what the participant last observed
    assert_eq!(observed(&b, 0), observed(&a, 0));
    for _ in 0..100 {
        a.step(dt).expect("step");
        b.step(dt).expect("step");
    }
    assert_eq!(a.snapshot_world(), b.snapshot_world());
    assert_eq!(a.participant_state(0), b.participant_state(0));
    assert_eq!(observed(&a, 0), observed(&b, 0));

    let mut other = empty_world(4, SolverBackend::Xpbd);
    other.add_participant(resident(2.0, 0.0)).expect("register");
    let before = other.snapshot_world();
    match other.restore_world(&snap) {
        Err(WorldSnapshotError::ParticipantState {
            index: 0,
            error: StateError::InvalidValue,
        }) => {}
        r => panic!("another law must be refused, got {r:?}"),
    }
    assert_eq!(other.snapshot_world(), before);

    let mut none = empty_world(4, SolverBackend::Xpbd);
    assert!(
        none.restore_world(&snap).is_err(),
        "no participant: refused"
    );
}

/// oracle (range): `G = 2⁶⁰` between bodies `2⁻¹⁰` apart makes the pair
/// force leave the range of `Fix128`. The substep fails with `OutOfRange`,
/// the world records the fault naming the participant, the participant's
/// payload is the one it had before, and the bodies move as in a world
/// without the participant (nothing was staged).
#[test]
fn an_out_of_range_force_is_a_fault_that_changes_nothing() {
    let build = |with: bool| {
        let mut w = empty_world(2, SolverBackend::Xpbd);
        let d = Fix128::from_ratio(1, 1024);
        w.add_body(RigidBody::new_dynamic(Vec3Fix::ZERO, Fix128::ONE));
        let mut b =
            RigidBody::new_dynamic(Vec3Fix::new(d, Fix128::ZERO, Fix128::ZERO), Fix128::ONE);
        b.velocity = Vec3Fix::new(Fix128::ZERO, Fix128::ONE, Fix128::ZERO);
        w.add_body(b);
        if with {
            w.add_participant(Box::new(NBodyParticipant::new(
                DirectSum::new(Fix128::from_int(1 << 60), Fix128::ZERO).expect("law"),
            )))
            .expect("register");
        }
        w
    };
    let mut w = build(true);
    let mut plain = build(false);
    let before = w.participant_state(0);
    let dt = Fix128::from_ratio(1, 64);
    assert!(w.step(dt).is_err(), "the step must report the fault");
    plain.step(dt).expect("nothing in this scene is refused");
    assert_eq!(
        w.fault(),
        Some(WorldFault::Participant {
            index: 0,
            kind: NBODY_PARTICIPANT_KIND,
            fault: ParticipantFault::OutOfRange,
        })
    );
    assert_eq!(w.participant_state(0), before);
    for k in 0..2 {
        assert_eq!(w.bodies[k].position, plain.bodies[k].position, "body {k}");
        assert_eq!(w.bodies[k].velocity, plain.bodies[k].velocity, "body {k}");
    }
}

/// oracle (identity): the participant's kind enters the world's law
/// identifier, and the crate's semantics identifier is the one the world is
/// asked with (a resident is a new law in the world, not a change of the
/// existing ones' semantics).
#[test]
fn the_law_identifier_names_the_resident() {
    let mut plain = empty_world(4, SolverBackend::Xpbd);
    plain.add_body(RigidBody::new_dynamic(Vec3Fix::ZERO, Fix128::ONE));
    let mut with = empty_world(4, SolverBackend::Xpbd);
    with.add_body(RigidBody::new_dynamic(Vec3Fix::ZERO, Fix128::ONE));
    with.add_participant(resident(1.0, 0.0)).expect("register");
    assert_ne!(
        plain.law_id(&PHYSICS_SEMANTICS_ID),
        with.law_id(&PHYSICS_SEMANTICS_ID)
    );
    assert_eq!(with.participant_kinds(), vec![NBODY_PARTICIPANT_KIND]);
}

/// Digest of the three-body scene after 256 frames.
fn three_body_digest(backend: SolverBackend) -> String {
    let mut world = three_bodies(4, backend);
    for _ in 0..256 {
        world.step(Fix128::from_ratio(1, 64)).expect("step");
    }
    let mut bytes = world.snapshot_world();
    bytes.extend(world.participant_state(0).expect("state"));
    Sha256::digest(&bytes)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

// world snapshot version 5: the version field and the checksum moved, the rest of the bytes did not
// re-pinned when the secondary chain was pinned: the header's semantics identifier (88cf6f85… ->
// 31eb4ab8…), its law_id and the checksum moved; the state did not (tests/world_snapshot_xv_88cf6f85.rs)
// re-pinned for world snapshot version 6 (damping a rate per second, body rates in the blob) and
// the semantics identifier e90000da…: the header, the version, the damping fields and the checksum
// moved; the bodies and the participant payload did not (no damping, no static collider here; the
// body state and payload after 256 frames hash the same as the build before that change)
// re-pinned for the semantics identifier c82742de… (each alice-det-math function pinned by its own
// id): the digest moved with the identifier
// re-pinned under aa8c72e9… (world snapshot version 9): from today's blob the main 5fc440bf bytes
// come back exactly with the header ids, the sleep rule and idle times as frames, no recurrence
// count and no lock or cloth section; the bodies and the participant state did not move
// re-pinned under PHYSICS_SEMANTICS_ID 0d77da7f… (the Fix128 transcendental functions computed wide and rounded once: the pins they reach re-recorded): the identifier in the header moved
// re-pinned under world snapshot version 11 (a cloth's area constraint): only the version in the header moved; the same tree with WORLD_SNAPSHOT_VERSION set back to 10 gives the previous pins bit for bit
// re-pinned under PHYSICS_SEMANTICS_ID 24736cec… (the new pin cloth self contact: the self-contact rest-shape filter and the halving-budget skip): the identifier in the header moved
// re-pinned under PHYSICS_SEMANTICS_ID d81fe378… (the TGS contact prepare reads every contact's approach and bounce before any warm start)
// re-pinned under PHYSICS_SEMANTICS_ID 9257a7b8… (the new pins static plane, dynamic vehicle and dynamic vehicle without aerodynamics): the identifier in the header moved; the same tree with the identifier set back to d81fe378… gives the previous pins bit for bit
// re-pinned under PHYSICS_SEMANTICS_ID 12b69825… (the new pin sdf collider contacts): the identifier in the header moved (d8d55c98… → eb3d3dc9…)
// re-pinned under PHYSICS_SEMANTICS_ID 0cbaea9d… (942b47c5, the try_step entries removed) and world snapshot version 12 (ff017ecf, a cloth's constraint rest values): the identifier and the version in the header moved (eb3d3dc9… → f44d1b3b…); the same tree with the identifier set back to 12b69825…, WORLD_SNAPSHOT_VERSION to 11 and no appended rest lists gives the previous pin bit for bit
// re-pinned under PHYSICS_SEMANTICS_ID da946cdb… (the mpm2d walls pin added and the fluid pbf pin re-recorded): the identifier in the header moved, nothing else
// re-pinned under PHYSICS_SEMANTICS_ID 9008e203… (the Law output pin binding_api added; no stepped bit moved): the identifier in the header moved, nothing else
// re-pinned under PHYSICS_SEMANTICS_ID b79b260a… (the Law output pin particle landing added): the identifier in the header moved, nothing else
const THREE_BODY_XPBD: &str = "e57e061fdd99d15dcaed1be34530fd9f37600d15d0e1362ed54f8ff21672b30f";
// re-pinned under PHYSICS_SEMANTICS_ID 24736cec… (the new pin cloth self contact: the self-contact rest-shape filter and the halving-budget skip): the identifier in the header moved
// re-pinned under PHYSICS_SEMANTICS_ID d81fe378… (the TGS contact prepare reads every contact's approach and bounce before any warm start)
// re-pinned under PHYSICS_SEMANTICS_ID 9257a7b8… (the new pins static plane, dynamic vehicle and dynamic vehicle without aerodynamics): the identifier in the header moved; the same tree with the identifier set back to d81fe378… gives the previous pins bit for bit
// re-pinned under PHYSICS_SEMANTICS_ID 12b69825… (the new pin sdf collider contacts): the identifier in the header moved (c84bbe4f… → c96f7804…)
// re-pinned under PHYSICS_SEMANTICS_ID 0cbaea9d… (942b47c5, the try_step entries removed) and world snapshot version 12 (ff017ecf, a cloth's constraint rest values): the identifier and the version in the header moved (c96f7804… → 015d7861…); the same tree with the identifier set back to 12b69825…, WORLD_SNAPSHOT_VERSION to 11 and no appended rest lists gives the previous pin bit for bit
// re-pinned under PHYSICS_SEMANTICS_ID da946cdb… (the mpm2d walls pin added and the fluid pbf pin re-recorded): the identifier in the header moved, nothing else
// re-pinned under PHYSICS_SEMANTICS_ID 9008e203… (the Law output pin binding_api added; no stepped bit moved): the identifier in the header moved, nothing else
// re-pinned under PHYSICS_SEMANTICS_ID b79b260a… (the Law output pin particle landing added): the identifier in the header moved, nothing else
const THREE_BODY_TGS: &str = "661aa87a0a2e1cc9be415ae2cacc0bc0da02472b068a8d2d45a765fecdaed2e8";

/// golden (determinism): the world snapshot and the participant payload of
/// the three-body scene after 256 frames, for each backend. CI runs this on
/// every operating system and on wasm32, so the bits are the same
/// everywhere.
#[test]
fn three_body_scene_digest_is_pinned() {
    let xpbd = three_body_digest(SolverBackend::Xpbd);
    let tgs = three_body_digest(SolverBackend::Tgs);
    println!("three-body digest xpbd {xpbd}");
    println!("three-body digest tgs {tgs}");
    assert_eq!(xpbd, THREE_BODY_XPBD);
    assert_eq!(tgs, THREE_BODY_TGS);
}

/// oracle (parallel): `step_parallel` gives the same blob on 1, 2 and 8
/// threads, and, in this scene without contacts, the same bodies and
/// participant payload as `step` (the whole blob differs because the
/// parallel path stores its batch bookkeeping, a known world-side gap).
#[cfg(feature = "parallel")]
#[test]
fn parallel_steps_agree_with_each_other_and_with_the_serial_path() {
    let run = |threads: usize| {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .expect("pool");
        pool.install(|| {
            let mut w = three_bodies(4, SolverBackend::Xpbd);
            for _ in 0..120 {
                w.step_parallel(Fix128::from_ratio(1, 64)).expect("step");
            }
            w
        })
    };
    let p1 = run(1);
    for t in [2, 8] {
        assert_eq!(run(t).snapshot_world(), p1.snapshot_world(), "{t} threads");
    }
    let mut s = three_bodies(4, SolverBackend::Xpbd);
    for _ in 0..120 {
        s.step(Fix128::from_ratio(1, 64)).expect("step");
    }
    for k in 0..3 {
        assert_eq!(s.bodies[k].position, p1.bodies[k].position, "body {k}");
        assert_eq!(s.bodies[k].velocity, p1.bodies[k].velocity, "body {k}");
    }
    assert_eq!(s.participant_state(0), p1.participant_state(0));
}

/// oracle (degenerate inputs, each with its stated result): no bodies and
/// one body stage nothing, observe a zero potential and report 0 and 1
/// bodies; two bodies at exactly the same position with `ε = 0` are skipped
/// (no force, zero potential, as `DirectSum::accelerations`); with `ε > 0`
/// the same pair has zero force (zero separation) and the finite potential
/// `−G·m₁·m₂/ε`.
#[test]
fn degenerate_inputs_have_their_stated_results() {
    let h = Fix128::from_ratio(1, 64);
    let run = |bodies: &[RigidBody], eps: f64| {
        let mut p = NBodyParticipant::new(law(1.0, eps));
        let mut acc = ForceAccumulator::new(bodies.len());
        {
            let mut ctx = SubstepCtx::new(bodies, &mut acc, 0, 1, h).expect("ctx");
            p.substep(&mut ctx, h).expect("substep");
        }
        let forces: Vec<Vec3Fix> = (0..bodies.len())
            .map(|i| acc.force(i).expect("slot"))
            .collect();
        let (u, n) = seen(&p);
        (forces, u, n)
    };
    let int = Fix128::from_int;
    assert_eq!(run(&[], 0.0), (vec![], Fix128::ZERO, int(0)));
    let one = [RigidBody::new_dynamic(Vec3Fix::ZERO, Fix128::ONE)];
    assert_eq!(run(&one, 0.0), (vec![Vec3Fix::ZERO], Fix128::ZERO, int(1)));
    let same = [
        RigidBody::new_dynamic(Vec3Fix::ZERO, Fix128::ONE),
        RigidBody::new_dynamic(Vec3Fix::ZERO, fx(2.0)),
    ];
    assert_eq!(
        run(&same, 0.0),
        (vec![Vec3Fix::ZERO; 2], Fix128::ZERO, int(2))
    );
    let (f, u, n) = run(&same, 0.5);
    assert_eq!(f, vec![Vec3Fix::ZERO; 2]);
    assert_eq!(u, -fx(4.0), "−G·m₁·m₂/ε = −1·1·2/0.5");
    assert_eq!(n, int(2));
}

/// The staged force of the first body along the line to the second (direction 2/3, 1/3, 2/3),
/// its size, and the potential, for two bodies `r` apart.
fn pair_of(g: Fix128, eps: f64, r: f64, m: [f64; 2]) -> (f64, f64, f64) {
    let bodies = [
        RigidBody::new_dynamic(Vec3Fix::ZERO, fx(m[0])),
        RigidBody::new_dynamic(
            Vec3Fix::new(fx(r * 2.0 / 3.0), fx(r / 3.0), fx(r * 2.0 / 3.0)),
            fx(m[1]),
        ),
    ];
    let law = DirectSum::new(g, fx(eps)).expect("law");
    let h = Fix128::from_ratio(1, 480);
    let mut p = NBodyParticipant::new(law);
    let mut acc = ForceAccumulator::new(2);
    {
        let mut ctx = SubstepCtx::new(&bodies, &mut acc, 0, 1, h).expect("ctx");
        p.substep(&mut ctx, h).expect("substep");
    }
    let (f, back) = (acc.force(0).expect("slot"), acc.force(1).expect("slot"));
    assert_eq!(f, -back, "r = {r:e}: the two forces cancel");
    let f = v3(f);
    let along = (2.0 * f[0] + f[1] + 2.0 * f[2]) / 3.0;
    (along, norm(f), f64_of(seen(&p).0))
}

/// Eight steps of 2⁻⁶⁴ (the divisions), and the relative part: 2⁻⁴⁰ at the switch between the
/// two forms, times three for the products of the near one, and a margin of three.
fn pair_bound(value: f64) -> f64 {
    8.0 / 18_446_744_073_709_551_616.0 + 9.0 / 1_099_511_627_776.0 * value.abs()
}

/// oracle: Newton's `F = G m₁ m₂ r / (r² + ε²)^{3/2}` and `U = −G m₁ m₂ / √(r² + ε²)` for one
/// pair of masses 1e3 and 1e6 on a slanting line, from 20 units to 1e18, on both sides of
/// 3.04e9 (where `r²` leaves the number format), for `G` = 1 and 0.001, without softening and
/// with a softening of the size of the distance or larger.
#[test]
fn a_far_pair_attracts_with_the_inverse_square() {
    let mut wrong = Vec::new();
    let mut compared = 0;
    for g in [1.0, 0.001] {
        for (r, eps) in [
            (2.0e1, 0.0),
            (1.0e3, 0.0),
            (1.0e4, 0.0),
            (1.0e5, 0.0),
            (1.0e6, 0.0),
            (1.0e7, 0.0),
            (1.0e9, 0.0),
            (3.0e9, 0.0),
            (3.1e9, 0.0),
            (1.0e12, 0.0),
            (1.0e18, 0.0),
            (1.0e4, 1.0e4),
            (2.9e9, 2.0e9),
            (4.0e9, 3.0e9),
            (1.0e6, 5.0e9),
        ] {
            let (along, size, u) = pair_of(fx(g), eps, r, [1.0e3, 1.0e6]);
            let rho = (r * r + eps * eps).sqrt();
            let force = g * 1.0e9 / rho / rho * (r / rho);
            let potential = -g * 1.0e9 / rho;
            println!("FARPAIR|g={g}|r={r:e}|eps={eps:e}|along={along:e}|newton={force:e}|u={u:e}|{potential:e}");
            compared += 1;
            if (along - force).abs() > pair_bound(force)
                || (size - force).abs() > pair_bound(force)
                || (u - potential).abs() > pair_bound(potential)
            {
                wrong.push(format!(
                    "G = {g}, r = {r:e}, eps = {eps:e}: force {along:e} for {force:e}, potential {u:e} for {potential:e}"
                ));
            }
        }
    }
    assert_eq!(compared, 30, "pairs compared");
    assert!(wrong.is_empty(), "{wrong:#?}");
}

/// The two forms meet: `G/r³` is 2⁻²⁴ at `r = 256` for `G = 1`. A thousandth of a unit to
/// either side the force is Newton's to 2⁻³⁸, and it falls from the near side to the far one.
#[test]
fn the_force_has_no_jump_where_its_form_changes() {
    let mut last = f64::INFINITY;
    for k in -8..=8 {
        let r = 256.0 + f64::from(k) / 1024.0;
        let (along, ..) = pair_of(Fix128::ONE, 0.0, r, [1.0, 1.0]);
        let newton = 1.0 / (r * r);
        assert!(
            (along / newton - 1.0).abs() < 1.0 / 274_877_906_944.0,
            "r = {r}: {along:e} for {newton:e}"
        );
        assert!(along < last, "r = {r}: {along:e} after {last:e}");
        last = along;
    }
}

/// A small `G` with a large and a small mass: `G` times the small mass alone would keep about
/// 25 bits. With `G = 2⁻³⁰` and masses 0.001 and 2³⁰ the force 300 units apart is `0.001/300²`,
/// whichever body is the heavy one.
#[test]
fn a_small_constant_keeps_its_digits_with_a_heavy_and_a_light_body() {
    let g = Fix128::from_raw(0, 1 << 34);
    let heavy = 1_073_741_824.0;
    for m in [[0.001, heavy], [heavy, 0.001]] {
        let (along, _, u) = pair_of(g, 0.0, 300.0, m);
        for (got, want) in [(along, 0.001 / 9.0e4), (u, -0.001 / 300.0)] {
            assert!(
                (got - want).abs() <= pair_bound(want),
                "{m:?}: {got:e} for {want:e}"
            );
        }
    }
}

/// oracle: free flight. Two bodies side by side, 2²⁰ apart so that their attraction moves them
/// by less than 1e-11 in the two seconds watched (twice the default time to sleep), at speeds
/// of 1e9 and 2.9e9 (the squares still fit), from the origin and from 2⁶¹: the world
/// takes every step without a fault, puts no body to sleep, and each place is `x₀ + 2 v`.
#[test]
fn fast_and_distant_bodies_fly_on() {
    let mut wrong = Vec::new();
    for x0 in [Fix128::ZERO, Fix128::from_int(1 << 61)] {
        for v in [1.0e9, 2.9e9] {
            let mut world = empty_world(8, SolverBackend::Xpbd);
            for y in [0.0, 1_048_576.0] {
                let mut b =
                    RigidBody::new_dynamic(Vec3Fix::new(x0, fx(y), Fix128::ZERO), Fix128::ONE);
                b.velocity = Vec3Fix::new(fx(v), Fix128::ZERO, Fix128::ZERO);
                world.add_body(b);
            }
            world
                .add_participant(resident(1.0, 0.05))
                .expect("register");
            let dt = Fix128::from_ratio(1, 64);
            let mut end = String::from("ran");
            for step in 0..128 {
                if let Err(e) = world.step(dt) {
                    end = format!("stopped at step {step}: {e}");
                    break;
                }
            }
            for (n, body) in world.bodies.iter().enumerate() {
                let flown = f64_of(body.position.x - x0);
                let sleeps = world.is_sleeping(n);
                println!(
                    "FAST|from={:e}|v={v:e}|body={n}|{end}|sleeps={sleeps}|flown={flown:e}",
                    f64_of(x0)
                );
                if end != "ran" || sleeps || (flown / (2.0 * v) - 1.0).abs() > 1.0e-12 {
                    wrong.push(format!(
                        "{:e}, {v:e}, body {n}: {end}, asleep {sleeps}, {flown:e}",
                        f64_of(x0)
                    ));
                }
            }
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}

/// One substep of width `h` of the listed form over `bodies` with stable ids `ids`: the staged
/// forces with the potential and the body count, or the fault. A refused substep must have
/// staged nothing and kept what the participant observed.
fn listed_substep(
    law: DirectSum,
    members: &[NBodyMember],
    bodies: &[RigidBody],
    ids: &[u64],
    h: Fix128,
) -> Result<(Vec<Vec3Fix>, Fix128, Fix128), ParticipantFault> {
    let mut p = NBodyParticipant::with_members(law, members.to_vec()).expect("a list");
    let mut acc = ForceAccumulator::new(bodies.len());
    let done = {
        let mut ctx = SubstepCtx::new(bodies, &mut acc, 0, 1, h)
            .expect("ctx")
            .with_body_stable_ids(ids);
        p.substep(&mut ctx, h)
    };
    let forces: Vec<Vec3Fix> = (0..bodies.len())
        .map(|i| acc.force(i).expect("slot"))
        .collect();
    let (u, n) = seen(&p);
    if let Err(fault) = done {
        assert_eq!(forces, vec![Vec3Fix::ZERO; bodies.len()], "staged");
        assert_eq!((u, n), (Fix128::ZERO, Fix128::ZERO), "observed");
        return Err(fault);
    }
    Ok((forces, u, n))
}

fn at(x: f64, y: f64, z: f64) -> Vec3Fix {
    Vec3Fix::new(fx(x), fx(y), fx(z))
}

/// oracle (Newton's law written out here): the listed form pulls a dynamic body of mass 2 at
/// `(3, 4, 0)` toward a static body of given mass 8 at the origin with `G·2·8/25` and toward a
/// second dynamic body of mass 4 at `(3, 4, 5)` with `G·2·4/25`. The static body gets no force,
/// a body that is not in the list gets none and pulls on nobody, and the potential holds the
/// three pairs. A second static member adds its pairs with the dynamic bodies and none with the
/// first static one: at the origin too, it doubles the pull of the first.
#[test]
fn listed_bodies_attract_and_the_others_do_not() {
    let g = 0.5;
    let bodies = [
        RigidBody::new_dynamic(at(1.0, 1.0, 1.0), fx(64.0)),
        RigidBody::new_static(Vec3Fix::ZERO),
        RigidBody::new_dynamic(at(3.0, 4.0, 0.0), fx(2.0)),
        RigidBody::new_dynamic(at(3.0, 4.0, 5.0), fx(4.0)),
        RigidBody::new_kinematic(Vec3Fix::ZERO),
    ];
    let ids = [70, 7, 3, 12, 5];
    let h = Fix128::from_ratio(1, 64);
    let close = |got: Vec3Fix, want: [f64; 3], what: &str| {
        for (c, (g, w)) in v3(got).iter().zip(want).enumerate() {
            assert!((g - w).abs() < 1.0e-15, "{what} {c}: {g} for {w}");
        }
    };
    let far = 50.0_f64.sqrt();
    for suns in [1.0, 2.0] {
        let mut members = vec![
            NBodyMember::dynamic(3),
            NBodyMember::fixed(7, fx(8.0)),
            NBodyMember::dynamic(12),
        ];
        if suns > 1.0 {
            members.push(NBodyMember::fixed(5, fx(8.0)));
        }
        let (f, u, n) = listed_substep(law(g, 0.0), &members, &bodies, &ids, h).expect("runs");
        assert_eq!(f[0], Vec3Fix::ZERO, "not listed");
        assert_eq!((f[1], f[4]), (Vec3Fix::ZERO, Vec3Fix::ZERO), "fixed");
        // |F| = 0.5·2·8/25 toward the origin, 0.5·2·4/25 along +z
        let sun = suns * g * 2.0 * 8.0 / 25.0;
        let other = g * 2.0 * 4.0 / 25.0;
        close(f[2], [-0.6 * sun, -0.8 * sun, other], "mass 2");
        // the second dynamic body, sqrt(50) from the origin
        let pull = suns * g * 4.0 * 8.0 / 50.0;
        close(
            f[3],
            [
                -3.0 / far * pull,
                -4.0 / far * pull,
                -5.0 / far * pull - other,
            ],
            "mass 4",
        );
        let want = -suns * g * 8.0 * (2.0 / 5.0 + 4.0 / far) - g * 2.0 * 4.0 / 5.0;
        assert!(
            (f64_of(u) - want).abs() < 1.0e-14,
            "{} for {want}",
            f64_of(u)
        );
        assert_eq!(n, Fix128::from_int(members.len() as i64));
    }
}

/// oracle: a crate that is not in the list flies as it does in a world without the attraction,
/// bit for bit, and the listed bodies fly as they do without the crate.
#[test]
fn a_body_outside_the_list_changes_nothing() {
    let run = |pair: bool, crate_too: bool| {
        let mut world = empty_world(4, SolverBackend::Xpbd);
        let mut ids = Vec::new();
        for (x, vy) in [(-1.0, -0.5), (1.0, 0.5)] {
            let mut b = RigidBody::new_dynamic(at(x, 0.0, 0.0), fx(1.0));
            b.velocity = at(0.0, vy, 0.0);
            let i = world.add_body(b);
            ids.push(world.body_stable_id(i).expect("id"));
        }
        if crate_too {
            let mut b = RigidBody::new_dynamic(at(0.0, 3.0, 1.0), fx(5.0));
            b.velocity = at(0.25, 0.0, 0.0);
            world.add_body(b);
        }
        if pair {
            let members = ids.iter().map(|&id| NBodyMember::dynamic(id)).collect();
            let p = NBodyParticipant::with_members(law(1.0, 0.0), members).expect("a list");
            world.add_participant(Box::new(p)).expect("register");
        }
        for _ in 0..100 {
            world.step(Fix128::from_ratio(1, 64)).expect("step");
        }
        let kept: Vec<_> = world
            .bodies
            .iter()
            .map(|b| (b.position, b.velocity))
            .collect();
        kept
    };
    let all = run(true, true);
    assert_eq!(all[2], run(false, true)[2], "the crate");
    assert_eq!(all[..2], run(true, false)[..], "the pair");
    assert_ne!(all[0], run(false, true)[0], "the pair is attracted at all");
}

/// oracle: a listed body that is gone, or whose type no longer fits its entry, in either
/// direction, fails the substep with `InvalidState` and stages nothing; through the world, the
/// step returns an error.
#[test]
fn a_listed_body_that_changed_fails_the_substep() {
    let h = Fix128::from_ratio(1, 64);
    let sun = || RigidBody::new_static(Vec3Fix::ZERO);
    let ball = |x: f64| RigidBody::new_dynamic(at(x, 0.0, 0.0), fx(1.0));
    let members = [
        NBodyMember::fixed(0, fx(4.0)),
        NBodyMember::dynamic(1),
        NBodyMember::dynamic(2),
    ];
    let run =
        |bodies: &[RigidBody], ids: &[u64]| listed_substep(law(1.0, 0.0), &members, bodies, ids, h);
    assert!(run(&[sun(), ball(2.0), ball(5.0)], &[0, 1, 2]).is_ok());
    // renumbered, as after a removal: found by its id
    assert!(run(&[ball(5.0), ball(2.0), sun()], &[2, 1, 0]).is_ok());
    let gone = Err(ParticipantFault::InvalidState);
    assert_eq!(run(&[sun(), ball(2.0)], &[0, 1]), gone, "removed");
    assert_eq!(
        run(&[sun(), ball(2.0), ball(5.0)], &[0, 1, 3]),
        gone,
        "another body in its place"
    );
    let fixed = RigidBody::new_static(at(5.0, 0.0, 0.0));
    assert_eq!(
        run(&[sun(), ball(2.0), fixed], &[0, 1, 2]),
        gone,
        "a dynamic one made static"
    );
    assert_eq!(
        run(&[ball(0.0), ball(2.0), ball(5.0)], &[0, 1, 2]),
        gone,
        "a static one made dynamic"
    );

    let mut world = empty_world(2, SolverBackend::Xpbd);
    for b in [sun(), ball(2.0), ball(5.0)] {
        world.add_body(b);
    }
    let p = NBodyParticipant::with_members(law(1.0, 0.0), members.to_vec()).expect("a list");
    world.add_participant(Box::new(p)).expect("register");
    world.step(h).expect("step");
    world.remove_body(1);
    assert!(world.step(h).is_err());
}

/// oracle: the speed limit of a listed body is `2²⁹` along each axis, for the velocity and for
/// the spin. At the limit the substep runs, one step of the number format past it it fails with
/// `OutOfRange` and nothing is staged. The attraction is far too weak here to move a speed. The
/// form without a list has no such limit. A pull that takes a slow body past the limit within
/// the substep fails as well, and the same pull over a quarter of the substep does not. Two
/// speeds are asked for only at the start of the substep: that of a fixed member, which no pull
/// moves, and one past the limit that the body's own pull would bring to nothing.
#[test]
fn a_listed_body_past_the_speed_limit_fails_the_substep() {
    let h = Fix128::from_ratio(1, 64);
    let members = [NBodyMember::dynamic(0), NBodyMember::dynamic(1)];
    let weak = DirectSum::new(Fix128::from_raw(0, 1), Fix128::ONE).expect("law");
    let limit = Fix128::from_int(1 << 29);
    let ulp = Fix128::from_raw(0, 1);
    let mut compared = 0;
    for axis in 0..3 {
        for sign in [Fix128::ONE, Fix128::NEG_ONE] {
            for spin in [false, true] {
                for (size, runs) in [(limit, true), (limit + ulp, false)] {
                    let mut c = [Fix128::ZERO; 3];
                    c[axis] = size * sign;
                    let v = Vec3Fix::new(c[0], c[1], c[2]);
                    let mut b = RigidBody::new_dynamic(at(0.0, 0.0, 0.0), Fix128::ONE);
                    if spin {
                        b.angular_velocity = v;
                    } else {
                        b.velocity = v;
                    }
                    let bodies = [b, RigidBody::new_dynamic(at(3.0, 4.0, 5.0), Fix128::ONE)];
                    let got = listed_substep(weak, &members, &bodies, &[0, 1], h).map(|_| ());
                    let want = if runs {
                        Ok(())
                    } else {
                        Err(ParticipantFault::OutOfRange)
                    };
                    assert_eq!(got, want, "axis {axis}, spin {spin}, runs {runs}");
                    let mut all = NBodyParticipant::new(weak);
                    let mut acc = ForceAccumulator::new(2);
                    let mut ctx = SubstepCtx::new(&bodies, &mut acc, 0, 1, h).expect("ctx");
                    assert_eq!(all.substep(&mut ctx, h), Ok(()), "without a list");
                    compared += 1;
                }
            }
        }
    }
    assert_eq!(compared, 24);
    // a = G·m/d² = 2³⁶ at a distance of 1: 2³⁰ over 1/64 s, 2²⁸ over 1/256 s
    let strong = DirectSum::new(Fix128::from_int(1 << 36), Fix128::ZERO).expect("law");
    let bodies = [
        RigidBody::new_dynamic(at(0.0, 0.0, 0.0), Fix128::ONE),
        RigidBody::new_dynamic(at(1.0, 0.0, 0.0), Fix128::ONE),
    ];
    let run = |h: Fix128| listed_substep(strong, &members, &bodies, &[0, 1], h).map(|_| ());
    assert_eq!(run(h), Err(ParticipantFault::OutOfRange));
    assert_eq!(run(Fix128::from_ratio(1, 256)), Ok(()));
    let half = DirectSum::new(Fix128::from_int(1 << 35), Fix128::ZERO).expect("law");
    for (speed, want) in [
        (limit, Ok(())),
        (limit + ulp, Err(ParticipantFault::OutOfRange)),
    ] {
        let along = |x: Fix128| Vec3Fix::new(x, Fix128::ZERO, Fix128::ZERO);
        let mut moved = RigidBody::new_kinematic(at(3.0, 4.0, 5.0));
        moved.velocity = along(speed);
        let fixed = [NBodyMember::dynamic(0), NBodyMember::fixed(1, Fix128::ONE)];
        let got = listed_substep(weak, &fixed, &[bodies[0], moved], &[0, 1], h).map(|_| ());
        assert_eq!(got, want, "a fixed member");
        // a pull of 2²⁹ over the substep along x, against the speed
        let (mut back, mut other) = (bodies[0], bodies[1]);
        back.velocity = along(-speed);
        other.velocity = along(Fix128::from_int(1 << 28));
        let got = listed_substep(half, &members, &[back, other], &[0, 1], h).map(|_| ());
        assert_eq!(got, want, "a body its pull brings back");
    }
}

/// oracle: a list with a repeated body, with a mass that is not positive or without a pair that
/// has a dynamic body is refused by name. The number of pairs is all but those of two fixed
/// members. Every part of the list, its order included, is in the state, and a state of another
/// list is refused.
#[test]
fn a_list_is_checked_counted_and_part_of_the_state() {
    let (dynamic, fixed) = (NBodyMember::dynamic, NBodyMember::fixed);
    let one = Fix128::ONE;
    let make = |m: &[NBodyMember]| NBodyParticipant::with_members(law(1.0, 0.5), m.to_vec());
    for (list, want) in [
        (vec![dynamic(1), dynamic(1)], NBodyError::RepeatedMember),
        (
            vec![dynamic(1), dynamic(2), fixed(1, one)],
            NBodyError::RepeatedMember,
        ),
        (
            vec![dynamic(1), fixed(2, Fix128::ZERO)],
            NBodyError::NonPositiveMemberMass,
        ),
        (
            vec![dynamic(1), fixed(2, -one)],
            NBodyError::NonPositiveMemberMass,
        ),
        (vec![], NBodyError::NoPair),
        (vec![dynamic(1)], NBodyError::NoPair),
        (vec![fixed(1, one), fixed(2, one)], NBodyError::NoPair),
    ] {
        assert_eq!(make(&list).err(), Some(want), "{list:?}");
    }
    for free in 0..7_u64 {
        for held in 0..5_u64 {
            let list: Vec<NBodyMember> = (0..free)
                .map(dynamic)
                .chain((free..free + held).map(|id| fixed(id, one)))
                .collect();
            // counted one by one
            let mut pairs = 0;
            for i in 0..list.len() {
                for j in 0..i {
                    if list[i].fixed_mass().is_none() || list[j].fixed_mass().is_none() {
                        pairs += 1;
                    }
                }
            }
            match make(&list) {
                Ok(p) => assert_eq!(p.pairs(99), Some(pairs), "{free} and {held}"),
                Err(e) => assert_eq!((e, pairs), (NBodyError::NoPair, 0), "{free} and {held}"),
            }
        }
    }
    assert_eq!(NBodyParticipant::new(law(1.0, 0.5)).pairs(5), Some(10));

    let state = |p: &NBodyParticipant| {
        let mut out = Vec::new();
        p.write_state(&mut out);
        out
    };
    let lists = [
        vec![dynamic(1), dynamic(2), fixed(3, one)],
        vec![dynamic(2), dynamic(1), fixed(3, one)],
        vec![dynamic(1), dynamic(2), fixed(4, one)],
        vec![
            dynamic(1),
            dynamic(2),
            fixed(3, one + Fix128::from_raw(0, 1)),
        ],
        vec![dynamic(1), dynamic(2), dynamic(3)],
        vec![dynamic(1), dynamic(2)],
    ];
    let mut all = vec![NBodyParticipant::new(law(1.0, 0.5))];
    all.extend(lists.iter().map(|l| make(l).expect("a list")));
    for (i, a) in all.iter().enumerate() {
        for (j, b) in all.iter().enumerate() {
            let want = if i == j {
                Ok(())
            } else {
                Err(StateError::InvalidValue)
            };
            assert_eq!(a.check_state(&state(b)), want, "{i} and {j}");
        }
    }
}

/// Pushes body 0 along x in the first substep it runs, and never again.
struct OnePush {
    force: Fix128,
    done: bool,
}

impl Participant for OnePush {
    fn kind(&self) -> ParticipantKind {
        ParticipantKind::new(0x4f4e_4350)
    }
    fn substep(&mut self, ctx: &mut SubstepCtx<'_>, _: Fix128) -> Result<(), ParticipantFault> {
        if !self.done {
            self.done = true;
            ctx.add_force(0, Vec3Fix::new(self.force, Fix128::ZERO, Fix128::ZERO))
                .map_err(|_| ParticipantFault::InvalidState)?;
        }
        Ok(())
    }
    fn observe(&self, _: &mut ObservationSink) {}
    fn write_state(&self, out: &mut Vec<u8>) {
        out.push(u8::from(self.done));
    }
    fn check_state(&self, _: &[u8]) -> Result<(), StateError> {
        Ok(())
    }
    fn read_state(&mut self, bytes: &[u8]) {
        self.done = bytes == [1];
    }
}

/// oracle (what the speed limit does not cover): a push by another participant that takes a
/// listed body from rest to `2³⁰` within one substep, more than `3.3·10⁸` past the limit, is not
/// seen in that substep. The next head refuses by name: the next step with one substep a step,
/// the same step with two. A push to half the limit is never refused.
#[test]
fn a_push_past_the_limit_is_refused_at_the_next_head() {
    let dt = Fix128::from_ratio(1, 64);
    let fault = Some(WorldFault::Participant {
        index: 0,
        kind: NBODY_PARTICIPANT_KIND,
        fault: ParticipantFault::OutOfRange,
    });
    for substeps in [1_i64, 2] {
        for (speed, refused) in [(1_i64 << 30, true), (1 << 28, false)] {
            let mut w = empty_world(substeps as usize, SolverBackend::Xpbd);
            for x in [0.0, 50.0] {
                w.add_body(RigidBody::new_dynamic(at(x, 9.0 * x, 0.0), Fix128::ONE));
            }
            let members = vec![NBodyMember::dynamic(0), NBodyMember::dynamic(1)];
            let pull = NBodyParticipant::with_members(law(1.0, 1.0), members).expect("a list");
            w.add_participant(Box::new(pull)).expect("register");
            let push = OnePush {
                force: Fix128::from_int(speed * 64 * substeps),
                done: false,
            };
            w.add_participant(Box::new(push)).expect("register");
            let first = w.step(dt);
            if substeps == 1 {
                assert!(first.is_ok(), "the substep of the push runs");
                let v = f64_of(w.bodies[0].velocity.x);
                assert!((v / speed as f64 - 1.0).abs() < 1.0e-6, "{v}");
                assert_eq!(w.step(dt).is_err(), refused);
            } else {
                assert_eq!(first.is_err(), refused);
            }
            assert_eq!(w.fault(), if refused { fault } else { None });
        }
    }
}
