//! Oracles of the water resident (`fluid_participant::FluidParticipant`), run through
//! `PhysicsWorld::step`:
//!
//! - a static coupled solid gives the same state, bit for bit, as `Fluid::with_sdf_body`
//!   stepped directly (the resident adds nothing to a scene the fluid already models);
//! - the frame damping, given as a retention per frame, does not depend on how many world
//!   substeps the frame has;
//! - momentum: over a body dropped into a closed tank, the change of the water's and the
//!   body's momentum, both summed here from the state (not from the resident's own
//!   counters), equals gravity plus the walls' impulse plus the damping and vorticity terms,
//!   within a rounding bound derived below.

use alice_physics_core::fluid::{Fluid, FluidConfig};
use alice_physics_core::fluid_participant::{FluidParticipant, FLUID_PARTICIPANT_KIND};
use alice_physics_core::math::{Fix128, Vec3Fix};
use alice_physics_core::sleeping::SleepConfig;
use alice_physics_core::solver::{PhysicsWorld, RigidBody, SolverConfig};
use alice_physics_core::world_participant::{ParticipantFault, WorldFault};

#[path = "support/fluid_cube_fixture.rs"]
mod fixture;

use fixture::{box_sdf, collider, fx, v};

/// `2^-64`, one unit in the last place of `Fix128`
const ULP: f64 = 1.0 / 18_446_744_073_709_551_616.0;

const S: f64 = 0.1;
const RHO0: f64 = 1000.0;

fn config() -> FluidConfig {
    let s = fx(S);
    let h = s * Fix128::from_int(2);
    FluidConfig {
        rest_spacing: s,
        kernel_radius: h,
        rest_density: fx(RHO0),
        particle_mass: FluidConfig::lattice_mass(fx(RHO0), h, s),
        ..FluidConfig::default()
    }
}

/// The lattice `(i + 1/2) s` filling `[0, w]^2 x [0, top]`, less the cells of `hole`
fn lattice(w: f64, top: f64, hole: Option<([f64; 3], [f64; 3])>) -> Vec<Vec3Fix> {
    let nx = (w / S).round() as i64;
    let ny = (top / S).round() as i64;
    let mut pts = Vec::new();
    for i in 0..nx {
        for j in 0..ny {
            for k in 0..nx {
                let p = [
                    (i as f64 + 0.5) * S,
                    (j as f64 + 0.5) * S,
                    (k as f64 + 0.5) * S,
                ];
                if let Some((lo, hi)) = hole {
                    if (0..3).all(|a| p[a] > lo[a] && p[a] < hi[a]) {
                        continue;
                    }
                }
                pts.push(v(p[0], p[1], p[2]));
            }
        }
    }
    pts
}

/// State of the resident at participant 0: `(steps, ledger vectors, positions, velocities)`
struct Read {
    ledger: [Vec3Fix; 6],
    positions: Vec<Vec3Fix>,
    velocities: Vec<Vec3Fix>,
}

fn fix_at(b: &[u8], at: usize) -> Fix128 {
    let hi = i64::from_le_bytes(b[at..at + 8].try_into().expect("8 bytes"));
    let lo = u64::from_le_bytes(b[at + 8..at + 16].try_into().expect("8 bytes"));
    Fix128::from_raw(hi, lo)
}

fn vec_at(b: &[u8], at: usize) -> Vec3Fix {
    Vec3Fix::new(fix_at(b, at), fix_at(b, at + 16), fix_at(b, at + 32))
}

/// Parse the resident's state (layout of `FluidParticipant::write_state`: version u32,
/// digest u64, steps u64, six ledger vectors, then position and velocity per particle)
fn read(world: &PhysicsWorld, n: usize) -> Read {
    let b = world
        .participant_state(0)
        .expect("participant 0 has a state");
    assert_eq!(b.len(), 20 + 6 * 48 + n * 96, "state length");
    let mut ledger = [Vec3Fix::ZERO; 6];
    for (k, slot) in ledger.iter_mut().enumerate() {
        *slot = vec_at(&b, 20 + 48 * k);
    }
    let base = 20 + 6 * 48;
    let positions = (0..n).map(|i| vec_at(&b, base + 96 * i)).collect();
    let velocities = (0..n).map(|i| vec_at(&b, base + 96 * i + 48)).collect();
    Read {
        ledger,
        positions,
        velocities,
    }
}

fn world(substeps: usize, gravity: Vec3Fix) -> PhysicsWorld {
    let mut w = PhysicsWorld::new(SolverConfig {
        substeps,
        gravity,
        damping_rate: Fix128::ZERO,
        ..SolverConfig::default()
    });
    // no body may fall asleep (sleep zeroes its velocity, a momentum change no ledger has)
    w.set_sleep_config(SleepConfig {
        time_to_sleep: Fix128::from_int(1_000_000),
        ..SleepConfig::default()
    });
    w
}

/// oracle (parity): a solid coupled to the resident through a static body at the origin
/// gives, frame by frame, the bits of a `Fluid` stepped directly with the same solid added
/// by `with_sdf_body` (one world substep per frame, so the resident steps the frame width;
/// the frame damping 0.99 is then applied as exactly 0.99). Two solids: an open tank and a
/// cube standing in the water.
#[test]
fn a_static_coupled_solid_steps_as_with_sdf_body_bit_for_bit() {
    let (w, top, c) = (0.8, 0.4, 0.2);
    let lo_c = (w - c) / 2.0;
    let tank = move || {
        let (wf, l, t) = (w as f32, (2.0 * S) as f32, (2.0 * top) as f32);
        collider(move |p| {
            let outer = box_sdf(p, [-l, -l, -l], [wf + l, t, wf + l]);
            let hole = box_sdf(p, [0.0, 0.0, 0.0], [wf, t + 1.0, wf]);
            outer.max(-hole)
        })
    };
    let cube = move || {
        let (a, b) = (lo_c as f32, (lo_c + c) as f32);
        collider(move |p| box_sdf(p, [a, 0.0, a], [b, c as f32, b]))
    };
    let r = 2.0 * S + 0.3;
    let tank_box = (v(-r, -r, -r), v(w + r, top + 2.0 * S, w + r));
    let cube_box = (
        v(lo_c - 0.3, -0.3, lo_c - 0.3),
        v(lo_c + c + 0.3, c + 0.3, lo_c + c + 0.3),
    );
    let pts = lattice(w, top, Some(([lo_c, 0.0, lo_c], [lo_c + c, c, lo_c + c])));
    let n = pts.len();
    let cfg = config();
    assert_eq!(
        cfg.damping,
        Fix128::from_ratio(99, 100),
        "the default retention is what this test applies"
    );

    let mut direct = Fluid::new(pts.clone(), cfg)
        .with_sdf_body(tank(), tank_box.0, tank_box.1)
        .with_sdf_body(cube(), cube_box.0, cube_box.1);

    let dt = Fix128::from_ratio(1, 60);
    let mut world = world(1, cfg.gravity);
    let a = world.add_body(RigidBody::new_static(Vec3Fix::ZERO));
    let b = world.add_body(RigidBody::new_static(Vec3Fix::ZERO));
    let mut resident = FluidParticipant::new(Fluid::new(pts, cfg), dt).expect("resident");
    resident
        .couple(
            world.body_stable_id(a).expect("id"),
            tank(),
            tank_box.0,
            tank_box.1,
        )
        .expect("tank");
    resident
        .couple(
            world.body_stable_id(b).expect("id"),
            cube(),
            cube_box.0,
            cube_box.1,
        )
        .expect("cube");
    world
        .add_participant(Box::new(resident))
        .expect("registered");
    assert_eq!(world.participant_kinds(), vec![FLUID_PARTICIPANT_KIND]);

    for frame in 0..40 {
        direct.step(dt);
        world.step(dt);
        assert_eq!(world.fault(), None, "frame {frame}");
        let got = read(&world, n);
        for i in 0..n {
            assert_eq!(
                got.positions[i], direct.positions[i],
                "frame {frame}: particle {i} position"
            );
            assert_eq!(
                got.velocities[i], direct.velocities[i],
                "frame {frame}: particle {i} velocity"
            );
        }
    }
}

/// Velocities after one frame of particles too far apart to interact, with no gravity and
/// a retention of 0.9 per frame, stepped in `world_substeps` world substeps
fn damped(world_substeps: usize) -> Vec<Vec3Fix> {
    let pts: Vec<Vec3Fix> = (0..4).map(|i| v(f64::from(i), 0.0, 0.0)).collect();
    let cfg = FluidConfig {
        gravity: Vec3Fix::ZERO,
        damping: fx(0.9),
        ..config()
    };
    let mut fluid = Fluid::new(pts, cfg);
    for (i, vel) in fluid.velocities.iter_mut().enumerate() {
        *vel = v(1.0 + i as f64, -0.5, 0.25);
    }
    let dt = Fix128::from_ratio(1, 60);
    let mut world = world(world_substeps, Vec3Fix::ZERO);
    world
        .add_participant(Box::new(
            FluidParticipant::new(fluid, dt).expect("resident"),
        ))
        .expect("registered");
    world.step(dt);
    assert_eq!(world.fault(), None);
    read(&world, 4).velocities
}

/// oracle (closed form): the retention 0.9 per frame gives `v * 0.9` after one frame however
/// many world substeps the frame has (1, 2 and 4 here). Bound per component: per world
/// substep of width `h`, the particle's velocity is recomputed as `(x + v h - x) / h` (two
/// roundings of half an ulp, the first divided by `h`: `ulp (1/h + 1)`), and the factor
/// `exp(ln(0.9) h / T)` is within 2 ulp relative of its value (`ln` and `exp` round to
/// nearest, the product and the quotient by `T` add one ulp each), so with `k` substeps the
/// difference from `v * 0.9` is at most `k ulp (k / T + 1) + 4 k |v| ulp`.
#[test]
fn the_frame_damping_does_not_depend_on_the_world_substep_count() {
    let one = damped(1);
    for k in [2usize, 4] {
        let got = damped(k);
        let frame = 60.0;
        for (i, (a, b)) in one.iter().zip(&got).enumerate() {
            for (ca, cb) in [(a.x, b.x), (a.y, b.y), (a.z, b.z)] {
                let speed = ca.to_f64().abs();
                let kf = k as f64;
                let bound = kf * ULP * (kf * frame + 1.0) + 4.0 * kf * speed * ULP;
                let diff = (ca - cb).to_f64().abs();
                assert!(
                    diff <= bound,
                    "{k} substeps, particle {i}: |dv| = {diff:e} over the bound {bound:e} (v = {})",
                    ca.to_f64()
                );
            }
        }
    }
    // the closed form itself, `v * 0.9`, on the one-substep run
    assert!(
        (one[0].x.to_f64() - 0.9).abs() < 1e-15,
        "v_x = {}",
        one[0].x.to_f64()
    );
}

/// `m * sum v` of the water and `M v` of the body, in `Fix128`
fn momenta(
    world: &PhysicsWorld,
    n: usize,
    m: Fix128,
    body: usize,
    mass: Fix128,
) -> (Vec3Fix, Vec3Fix) {
    let r = read(world, n);
    let sum = r.velocities.iter().fold(Vec3Fix::ZERO, |a, b| a + *b);
    (sum * m, world.bodies[body].velocity * mass)
}

fn largest(v: Vec3Fix) -> f64 {
    v.x.to_f64()
        .abs()
        .max(v.y.to_f64().abs())
        .max(v.z.to_f64().abs())
}

/// Lattice points within a kernel radius of 2 s of a particle (a ball of radius 2 on the
/// unit lattice, the particle itself excluded): the most boundary partners a particle can
/// have on a lattice of spacing s
const PARTNERS: f64 = 32.0;

/// The rounding bound on the momentum identity of one world substep of width `h` (here one
/// frame), per component, N s. With `n` water particles of mass `m`, `I` constraint
/// iterations, `S` fluid substeps of width `d = h / S`, `B` fixed boundary particles, `K`
/// coupled bodies and a body of mass `M` (`ulp = 2^-64`):
///
/// - constraints, per fluid substep and particle: the predicted position rounds once (half
///   an ulp) and each iteration's correction twice (one ulp in all, the fluid MODEL
///   "Newton 3"); the fluid-pair terms cancel exactly (products round to nearest and are odd,
///   quotients truncate symmetrically), and the solids' credits equal the fluid's share of
///   them exactly. A wall pair's credit rounds by one ulp apart from the fluid's share, for
///   at most `PARTNERS` wall pairs per particle and iteration. One ulp of position is
///   `m / d` of momentum: `(m / d) ulp n (I + 1/2 + I PARTNERS)`;
/// - the velocity `(x* - x) / d` rounds once (half an ulp, `m ulp / 2` of momentum per
///   particle), and XSPH viscosity and cohesion scale each particle's exactly cancelling
///   pair sum by one product each (half an ulp apiece): `m ulp n 3/2`;
/// - forces to impulses: each wall particle's and each body's force rounds by `m / d^2`
///   and by `d` (one ulp of impulse apiece): `ulp (B + K)`; the contact pushes, per particle,
///   pass and body, round once by `m / d` and once by `d`: `2 ulp n 4 K`;
/// - `m * sum v` (the test) and the ledger's `m * stage` round once each, half an ulp
///   apiece: `4 ulp` for the two momenta and the two terms read;
/// - the body: the staged force `J / h` rounds once and the world multiplies it by `h`
///   (two ulp of impulse plus the quotient's truncation, `|J| ulp`), and the body's velocity
///   update rounds within `2 ulp` per world substep (`M` times that, plus `M ulp / h` if the
///   velocity is taken from a position difference).
///
/// Every term is multiplied by `S` (substeps per world substep) where it is per fluid
/// substep.
#[allow(
    clippy::too_many_arguments,
    reason = "the counts of the derivation, named"
)]
fn ledger_bound(
    n: f64,
    m: f64,
    iterations: f64,
    substeps: f64,
    h: f64,
    walls: f64,
    bodies: f64,
    body_mass: f64,
    impulse: f64,
) -> f64 {
    let d = h / substeps;
    let constraints = (m / d) * n * (iterations + 0.5 + iterations * PARTNERS);
    let velocity = m * n * 1.5;
    let forces = walls + bodies + 2.0 * n * 4.0 * bodies;
    let per_substep = constraints + velocity + forces;
    let body = 2.0 + impulse + body_mass * (2.0 + 1.0 / h);
    ULP * (substeps * per_substep + 4.0 + body)
}

/// A cube of side 0.2 m and density 500 kg/m^3 (mass 4 kg) dropped from 0.2 m above the
/// water of a closed tank (fixed boundary particles), coupled to the resident; one world
/// substep per frame and the fluid's default 2 substeps inside it. Returns the largest
/// per-frame residual over its bound.
fn drop_ledger(cfg: FluidConfig, frames: usize) -> f64 {
    let (w, top, side) = (0.8, 0.4, 0.2);
    let s = fx(S);
    let pts = lattice(w, top, None);
    let n = pts.len();
    let boundary = Fluid::box_boundary(Vec3Fix::ZERO, v(w, 1.2, w), s, 2);
    let walls = boundary.len();
    let fluid = Fluid::new(pts, cfg).with_boundary(boundary);
    let dt = Fix128::from_ratio(1, 60);
    let mut world = world(1, cfg.gravity);
    let mass = Fix128::from_int(4);
    let mut cube = RigidBody::new(v(0.4, top + 0.2 + side / 2.0, 0.4), mass);
    let inertia = 4.0 * side * side / 6.0;
    cube.inv_inertia = v(1.0 / inertia, 1.0 / inertia, 1.0 / inertia);
    let body = world.add_body(cube);
    let half = (side / 2.0) as f32;
    let solid = collider(move |p| box_sdf(p, [-half; 3], [half; 3]));
    let reach = side / 2.0 + 0.3;
    let mut resident = FluidParticipant::new(fluid, dt).expect("resident");
    resident
        .couple(
            world.body_stable_id(body).expect("id"),
            solid,
            v(-reach, -reach, -reach),
            v(reach, reach, reach),
        )
        .expect("coupled");
    world
        .add_participant(Box::new(resident))
        .expect("registered");

    let m = cfg.particle_mass;
    let g = cfg.gravity;
    let d = dt / Fix128::from_int(cfg.substeps as i64);
    // gravity per fluid substep is `g d` rounded once and added to every particle
    let fluid_gravity = (g * d) * Fix128::from_int((n * cfg.substeps) as i64) * m;
    let mut worst = 0.0_f64;
    let mut moved = 0.0_f64;
    for frame in 0..frames {
        let (pf0, pb0) = momenta(&world, n, m, body, mass);
        world.step(dt);
        assert_eq!(world.fault(), None, "frame {frame}");
        let (pf1, pb1) = momenta(&world, n, m, body, mass);
        let r = read(&world, n);
        let [_, _, wall_impulse, to_bodies, damping, vorticity] = r.ledger;
        let body_gravity = g * dt * mass;
        let change = (pf1 - pf0) + (pb1 - pb0);
        let expected = fluid_gravity + body_gravity + wall_impulse + damping + vorticity;
        let residual = largest(change - expected);
        let bound = ledger_bound(
            n as f64,
            m.to_f64(),
            cfg.iterations as f64,
            cfg.substeps as f64,
            dt.to_f64(),
            walls as f64,
            1.0,
            4.0,
            largest(to_bodies),
        );
        assert!(
            residual <= bound,
            "frame {frame}: |momentum change - terms| = {residual:e} N s over the bound {bound:e}"
        );
        worst = worst.max(residual / bound);
        moved = moved.max(largest(to_bodies));
        if frame % 5 == 0 {
            let b = &world.bodies[body];
            eprintln!(
                "frame {frame}: body y {:.4} vy {:.4}, impulse from the water {:.4} N s, residual / bound {:.2e}",
                b.position.y.to_f64(),
                b.velocity.y.to_f64(),
                to_bodies.y.to_f64(),
                residual / bound
            );
        }
    }
    eprintln!("drop ledger: worst residual / bound = {worst:e}, largest impulse to the body {moved:e} N s");
    assert!(
        moved > 1e-3,
        "the water must push the body for the identity to say anything ({moved:e} N s)"
    );
    worst
}

/// oracle (conservation): damping 1 and no vorticity confinement, so only gravity and the
/// walls change the water's and the body's momentum together
#[test]
fn the_momentum_ledger_closes_over_a_dropped_body_without_damping() {
    let cfg = FluidConfig {
        damping: Fix128::ONE,
        vorticity_strength: Fix128::ZERO,
        ..config()
    };
    drop_ledger(cfg, 60);
}

/// oracle (conservation with the non-conservative terms): the default damping 0.99 and
/// vorticity confinement 1e-3, carried by the ledger as terms
#[test]
fn the_momentum_ledger_carries_damping_and_vorticity() {
    drop_ledger(config(), 60);
}

/// A cube (side 0.2 m, 4 kg, density 500 kg/m^3) dropped into a closed tank, with a second
/// body added before it; the cube is coupled by its stable id. Returns the world, the water
/// particle count and the cube's and the other body's indices.
fn floating_scene() -> (PhysicsWorld, usize, usize, usize) {
    let (w, top, side) = (0.8, 0.4, 0.2);
    let cfg = config();
    let pts = lattice(w, top, None);
    let n = pts.len();
    let boundary = Fluid::box_boundary(Vec3Fix::ZERO, v(w, 1.2, w), fx(S), 2);
    let fluid = Fluid::new(pts, cfg).with_boundary(boundary);
    let dt = Fix128::from_ratio(1, 60);
    let mut world = world(1, cfg.gravity);
    let other = world.add_body(RigidBody::new_static(v(5.0, 5.0, 5.0)));
    // dropped from 0.2 m above the surface (examples/fluid_resident_floating_box.rs: it
    // settles at a centre of 0.41 m moving at 0.014 m/s after 1 s)
    let cube = world.add_body(RigidBody::new(v(0.4, top + 0.2, 0.4), Fix128::from_int(4)));
    let half = (side / 2.0) as f32;
    let solid = collider(move |p| box_sdf(p, [-half; 3], [half; 3]));
    let reach = side / 2.0 + 0.3;
    let mut resident = FluidParticipant::new(fluid, dt).expect("resident");
    resident
        .couple(
            world.body_stable_id(cube).expect("id"),
            solid,
            v(-reach, -reach, -reach),
            v(reach, reach, reach),
        )
        .expect("coupled");
    world
        .add_participant(Box::new(resident))
        .expect("registered");
    (world, n, cube, other)
}

/// oracle (identity under renumbering): removing another body swap-removes the bodies, so
/// the cube moves from index 1 to index 0; the resident finds it by its stable id and keeps
/// holding it up. After 1 s a cube in free fall would be 4.9 m below its start, moving at
/// 9.8 m/s; the coupled cube stays above the floor (its centre above `a/2 + s/2` = 0.15 m)
/// and moves at under 0.5 m/s. A coupling that loses the body faults the resident, which
/// the per-frame fault check reads.
#[test]
fn a_coupled_body_keeps_its_coupling_when_another_body_is_removed() {
    let (mut world, _, cube, other) = floating_scene();
    assert_eq!((other, cube), (0, 1));
    let id = world.body_stable_id(cube).expect("id");
    world.remove_body(other).expect("removed");
    assert_eq!(world.body_stable_id(0), Some(id), "the cube is body 0 now");
    let dt = Fix128::from_ratio(1, 60);
    for frame in 0..60 {
        world.step(dt);
        assert_eq!(world.fault(), None, "frame {frame}");
    }
    let (y, vy) = (
        world.bodies[0].position.y.to_f64(),
        world.bodies[0].velocity.y.to_f64(),
    );
    assert!(y > 0.15, "the water holds the cube up: centre at {y} m");
    assert!(
        vy.abs() < 0.5,
        "the cube floats nearly at rest: v_y = {vy} m/s"
    );
}

/// oracle (refusal): a coupled body that leaves the world faults the resident with
/// `InvalidState` on the next substep (it is not silently dropped), and the world records it
#[test]
fn removing_the_coupled_body_faults_the_resident() {
    let (mut world, _, cube, _) = floating_scene();
    world.remove_body(cube).expect("removed");
    world.step(Fix128::from_ratio(1, 60));
    match world.fault() {
        Some(WorldFault::Participant { index, kind, fault }) => {
            assert_eq!((index, kind), (0, FLUID_PARTICIPANT_KIND));
            assert_eq!(fault, ParticipantFault::InvalidState);
        }
        other => panic!("expected the resident's fault, got {other:?}"),
    }
}

/// `decouple` removes the body from the water (its solid and its stable id) and refuses one
/// that is not coupled
#[test]
fn decouple_removes_the_solid() {
    let mut resident =
        FluidParticipant::new(Fluid::new(lattice(0.4, 0.2, None), config()), Fix128::ONE)
            .expect("resident");
    let solid = collider(|p| box_sdf(p, [-0.1; 3], [0.1; 3]));
    resident
        .couple(7, solid, v(-0.4, -0.4, -0.4), v(0.4, 0.4, 0.4))
        .expect("coupled");
    assert_eq!(resident.fluid().body_count(), 1);
    assert!(!resident.decouple(8));
    assert!(resident.decouple(7));
    assert_eq!(resident.coupled(), &[] as &[u64]);
    assert_eq!(resident.fluid().body_count(), 0);
}
