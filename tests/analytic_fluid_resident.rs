//! Oracles of the water resident (`fluid_participant::FluidParticipant`), run through
//! `PhysicsWorld::step`:
//!
//! - a static coupled solid gives the same state, bit for bit, as `Fluid::with_sdf_body`
//!   stepped directly (the resident adds nothing to a scene the fluid already models);
//! - the damping, a rate per second, does not depend on how many world
//!   substeps the frame has;
//! - momentum: over a body dropped into a closed tank, the change of the water's and the
//!   body's momentum, both summed here from the state (not from the resident's own
//!   counters), equals gravity plus the walls' impulse plus the damping and vorticity terms,
//!   within a rounding bound derived below.

use alice_physics_core::det_math::sqrt64;
use alice_physics_core::fluid::{DampingRate, Fluid, FluidConfig};
use alice_physics_core::fluid_participant::{FluidParticipant, FLUID_PARTICIPANT_KIND};
use alice_physics_core::math::{Fix128, QuatFix, Vec3Fix};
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
    ledger: [Vec3Fix; 8],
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
/// digest u64, steps u64, eight ledger vectors, then position and velocity per particle)
fn read(world: &PhysicsWorld, n: usize) -> Read {
    let b = world
        .participant_state(0)
        .expect("participant 0 has a state");
    assert_eq!(b.len(), 20 + 8 * 48 + n * 96, "state length");
    let mut ledger = [Vec3Fix::ZERO; 8];
    for (k, slot) in ledger.iter_mut().enumerate() {
        *slot = vec_at(&b, 20 + 48 * k);
    }
    let base = 20 + 8 * 48;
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
/// the damping rate 0.6 per second acts inside that step in both). Two solids: an open tank and a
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
    let cfg = FluidConfig {
        damping_rate: rate_of(0.99),
        ..config()
    };

    let mut direct = Fluid::new(pts.clone(), cfg)
        .with_sdf_body(tank(), tank_box.0, tank_box.1)
        .expect("the tank has no walls")
        .with_sdf_body(cube(), cube_box.0, cube_box.1)
        .expect("the cube has no walls");

    let dt = Fix128::from_ratio(1, 60);
    let mut world = world(1, cfg.gravity);
    let a = world.add_body(RigidBody::new_static(Vec3Fix::ZERO));
    let b = world.add_body(RigidBody::new_static(Vec3Fix::ZERO));
    let mut resident = FluidParticipant::new(Fluid::new(pts, cfg)).expect("resident");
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
        direct.step(dt).expect("no solid of this fluid has walls");
        assert_eq!(world.step(dt), Ok(()), "frame {frame}");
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

/// The damping rate (1/s) that keeps `retention` of a velocity over 1/60 s
fn rate_of(retention: f64) -> DampingRate {
    DampingRate::new(-fx(retention).ln() * Fix128::from_int(60)).expect("a loss is a rate >= 0")
}

/// Velocities after one frame of particles too far apart to interact, with no gravity and
/// the damping rate that keeps 0.9 per frame, stepped in `world_substeps` world substeps
fn damped(world_substeps: usize) -> Vec<Vec3Fix> {
    let pts: Vec<Vec3Fix> = (0..4).map(|i| v(f64::from(i), 0.0, 0.0)).collect();
    let cfg = FluidConfig {
        gravity: Vec3Fix::ZERO,
        damping_rate: rate_of(0.9),
        ..config()
    };
    let mut fluid = Fluid::new(pts, cfg);
    for (i, vel) in fluid.velocities.iter_mut().enumerate() {
        *vel = v(1.0 + i as f64, -0.5, 0.25);
    }
    let dt = Fix128::from_ratio(1, 60);
    let mut world = world(world_substeps, Vec3Fix::ZERO);
    world
        .add_participant(Box::new(FluidParticipant::new(fluid).expect("resident")))
        .expect("registered");
    assert_eq!(world.step(dt), Ok(()));
    assert_eq!(world.fault(), None);
    read(&world, 4).velocities
}

/// oracle (closed form): the rate `k = -60 ln 0.9 = 6.33 /s` gives `v * 0.9` after one frame however
/// many world substeps the frame has (1, 2 and 4 here). Bound per component: per world
/// substep of width `h`, the particle's velocity is recomputed as `(x + v h - x) / h` (two
/// roundings of half an ulp, the first divided by `h`: `ulp (1/h + 1)`), and the factor
/// `exp(-(k h))` is within `k + 2` ulp relative of its value (`h` is off by at most one ulp,
/// so `k h` by `k` ulp; the product and `exp` add one each), so two runs of 1 and `n` world
/// substeps differ by at most `n ulp (n / T + 1) + (n + 1) (k + 2) |v| ulp`.
#[test]
fn the_frame_damping_does_not_depend_on_the_world_substep_count() {
    let one = damped(1);
    for k in [2usize, 4] {
        let got = damped(k);
        let frame = 60.0;
        let rate = rate_of(0.9).per_second().to_f64();
        for (i, (a, b)) in one.iter().zip(&got).enumerate() {
            for (ca, cb) in [(a.x, b.x), (a.y, b.y), (a.z, b.z)] {
                let speed = ca.to_f64().abs();
                let kf = k as f64;
                let bound = kf * ULP * (kf * frame + 1.0) + (kf + 1.0) * (rate + 2.0) * speed * ULP;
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

/// oracle (closed form, f64 `exp`, not the crate's): through the world, free particles
/// without gravity decay as `v0 exp(-k T)` per component for 1, 2 and 4 world substeps at 60
/// and 120 Hz, and the ledger's damping term of the last substep is
/// `m (exp(-k h) - 1) sum v`, `v` the closed form at that substep's start.
///
/// Bound per component after `N` world substeps of width `h = 1 / N` s: each recomputes the
/// velocity twice (the fluid's 2 substeps) as `(x + v d - x) / d`, `2 ulp (2 N + 1)`, and
/// multiplies it by a factor off by `(2 k + 2) ulp` relative (`h` off by 2 ulp after two
/// divisions, one each for the product and `exp`); 4 f64 epsilons for the reference. The
/// ledger term is a difference of two such sums times `m`.
#[test]
#[allow(
    clippy::disallowed_methods,
    reason = "analytic reference: f64 closed form exp(-k T) for free particles in the world"
)]
fn the_resident_damps_as_the_closed_form() {
    let (k, n) = (2.0_f64, 4usize);
    // under half a metre of travel, so the neighbour grid stays small
    let v0 = |i: usize| [0.125 * (1.0 + i as f64), -0.0625, 0.03125];
    let mut compared = 0;
    for hz in [60usize, 120] {
        for substeps in [1usize, 2, 4] {
            let cfg = FluidConfig {
                gravity: Vec3Fix::ZERO,
                damping_rate: DampingRate::new(Fix128::from_int(2)).expect("2 per second"),
                ..config()
            };
            // 0.5 m apart along y with the same y velocity: over the kernel radius for good
            let pts = (0..n).map(|i| v(0.0, 0.5 * i as f64, 0.0)).collect();
            let mut fluid = Fluid::new(pts, cfg);
            for (i, vel) in fluid.velocities.iter_mut().enumerate() {
                let [x, y, z] = v0(i);
                *vel = v(x, y, z);
            }
            let mut world = world(substeps, Vec3Fix::ZERO);
            world
                .add_participant(Box::new(FluidParticipant::new(fluid).expect("resident")))
                .expect("registered");
            for _ in 0..hz {
                assert_eq!(world.step(Fix128::from_ratio(1, hz as i64)), Ok(()));
            }
            let steps = (hz * substeps) as f64;
            let h = 1.0 / steps;
            let got = read(&world, n);
            let bound = |speed: f64| {
                steps * (2.0 * ULP * (2.0 * steps + 1.0) + (2.0 * k + 2.0) * speed * ULP)
                    + 4.0 * f64::EPSILON * speed
            };
            let mut sum = [0.0_f64; 3];
            let mut slack = [0.0_f64; 3];
            for (i, vel) in got.velocities.iter().enumerate() {
                for (c, (g, v0)) in [vel.x, vel.y, vel.z].iter().zip(v0(i)).enumerate() {
                    let want = v0 * (-k).exp();
                    let diff = (g.to_f64() - want).abs();
                    assert!(
                        diff <= bound(v0.abs()),
                        "{hz} Hz, {substeps} substeps, particle {i}.{c}: {} vs {want} (|d| {diff:e}, bound {:e})",
                        g.to_f64(),
                        bound(v0.abs())
                    );
                    sum[c] += v0 * (-k * (1.0 - h)).exp();
                    slack[c] += 2.0 * bound(v0.abs());
                    compared += 1;
                }
            }
            let m = cfg.particle_mass.to_f64();
            let term = got.ledger[4];
            for (c, t) in [term.x, term.y, term.z].iter().enumerate() {
                let want = m * (-k * h).exp_m1() * sum[c];
                let tol = m * slack[c] + 4.0 * ULP;
                assert!(
                    want.abs() > 1e3 * tol,
                    "the term must stand above its bound"
                );
                assert!(
                    (t.to_f64() - want).abs() <= tol,
                    "{hz} Hz, {substeps} substeps, ledger {c}: {} vs {want} (bound {tol:e})",
                    t.to_f64()
                );
            }
        }
    }
    assert_eq!(compared, 72);
}

/// A state saved by water of one damping rate is refused by water of another, and taken by
/// water of the same one
#[test]
fn a_state_of_another_damping_rate_is_refused() {
    use alice_physics_core::world_participant::{Participant, StateError};
    let of = |retention| {
        let cfg = FluidConfig {
            damping_rate: rate_of(retention),
            ..config()
        };
        FluidParticipant::new(Fluid::new(lattice(0.4, 0.2, None), cfg)).expect("resident")
    };
    let mut state = Vec::new();
    of(0.99).write_state(&mut state);
    assert_eq!(of(0.99).check_state(&state), Ok(()));
    assert_eq!(of(0.98).check_state(&state), Err(StateError::InvalidValue));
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
    let mut resident = FluidParticipant::new(fluid).expect("resident");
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
    // the water's push on the body, measured from the body's state alone (never from the
    // ledger's to_bodies, which a mutation may inflate): m |dv - g dt| per frame, summed
    let mut pushed = 0.0_f64;
    // the floor for "the water pushed the body": 1 % of the body's weight impulse over the
    // run, m |g| frames dt (4 kg x 9.81 m/s^2 x 1 s = 39 N s at 60 frames); a body that
    // floats is carried by the water for most of the run, about two orders above it
    let push_floor = 0.01 * mass.to_f64() * largest(g) * frames as f64 * dt.to_f64();
    for frame in 0..frames {
        let vb0 = world.bodies[body].velocity;
        let (pf0, pb0) = momenta(&world, n, m, body, mass);
        assert_eq!(world.step(dt), Ok(()), "frame {frame}");
        assert_eq!(world.fault(), None, "frame {frame}");
        let (pf1, pb1) = momenta(&world, n, m, body, mass);
        let r = read(&world, n);
        let [_, _, wall_impulse, _, damping, vorticity, _, _] = r.ledger;
        let body_gravity = g * dt * mass;
        let to_body = (world.bodies[body].velocity - vb0) * mass - body_gravity;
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
            largest(to_body),
        );
        assert!(
            residual <= bound,
            "frame {frame}: |momentum change - terms| = {residual:e} N s over the bound {bound:e}"
        );
        worst = worst.max(residual / bound);
        pushed += largest(to_body);
        if frame % 5 == 0 {
            let b = &world.bodies[body];
            eprintln!(
                "frame {frame}: body y {:.4} vy {:.4}, impulse from the water {:.4} N s, residual / bound {:.2e}",
                b.position.y.to_f64(),
                b.velocity.y.to_f64(),
                to_body.y.to_f64(),
                residual / bound
            );
        }
    }
    eprintln!("drop ledger: worst residual / bound = {worst:e}, push on the body from its state {pushed:e} N s over the floor {push_floor:e} N s");
    assert!(
        pushed > push_floor,
        "the water must push the body for the identity to say anything ({pushed:e} N s, floor {push_floor:e})"
    );
    worst
}

/// oracle (conservation): no damping and no vorticity confinement, so only gravity and the
/// walls change the water's and the body's momentum together
#[test]
fn the_momentum_ledger_closes_over_a_dropped_body_without_damping() {
    let cfg = FluidConfig {
        damping_rate: DampingRate::NONE,
        vorticity_strength: Fix128::ZERO,
        ..config()
    };
    drop_ledger(cfg, 60);
}

/// oracle (conservation with the non-conservative terms): a damping rate of 0.6 per second and
/// vorticity confinement 1e-3, carried by the ledger as terms
#[test]
fn the_momentum_ledger_carries_damping_and_vorticity() {
    let cfg = FluidConfig {
        damping_rate: rate_of(0.99),
        ..config()
    };
    drop_ledger(cfg, 60);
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
    let mut world = world(1, cfg.gravity);
    let other = world.add_body(RigidBody::new_static(v(5.0, 5.0, 5.0)));
    // dropped from 0.2 m above the surface (examples/fluid_resident_floating_box.rs: it
    // settles at a centre of 0.41 m moving at 0.014 m/s after 1 s)
    let cube = world.add_body(RigidBody::new(v(0.4, top + 0.2, 0.4), Fix128::from_int(4)));
    let half = (side / 2.0) as f32;
    let solid = collider(move |p| box_sdf(p, [-half; 3], [half; 3]));
    let reach = side / 2.0 + 0.3;
    let mut resident = FluidParticipant::new(fluid).expect("resident");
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
        assert_eq!(world.step(dt), Ok(()), "frame {frame}");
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
    assert!(world.step(Fix128::from_ratio(1, 60)).is_err());
    match world.fault() {
        Some(WorldFault::Participant { index, kind, fault }) => {
            assert_eq!((index, kind), (0, FLUID_PARTICIPANT_KIND));
            assert_eq!(fault, ParticipantFault::InvalidState);
        }
        other => panic!("expected the resident's fault, got {other:?}"),
    }
}

/// `decouple` removes the body's stable id from the coupling and refuses one that is not
/// coupled (that the water drops the body's solid with it is the library test
/// `coupling_is_once_per_body_and_decoupling_undoes_it`)
#[test]
fn decouple_removes_the_solid() {
    let mut resident =
        FluidParticipant::new(Fluid::new(lattice(0.4, 0.2, None), config())).expect("resident");
    let solid = collider(|p| box_sdf(p, [-0.1; 3], [0.1; 3]));
    resident
        .couple(7, solid, v(-0.4, -0.4, -0.4), v(0.4, 0.4, 0.4))
        .expect("coupled");
    assert_eq!(resident.coupled(), &[7]);
    assert!(!resident.decouple(8));
    assert!(resident.decouple(7));
    assert_eq!(resident.coupled(), &[] as &[u64]);
}

/// The box `[-h, h]^3` in its body frame (closed-form distance and outward normal)
fn body_box(h: f64) -> alice_physics_core::sdf_collider::SdfCollider {
    let h = h as f32;
    collider(move |p| box_sdf(p, [-h; 3], [h; 3]))
}

/// A box of side `side` and density `rho_b` dropped onto the undamped water of spacing `s`,
/// read over the fourth second (frames 181 to 240)
struct Settled {
    /// Mean centre height
    mean: f64,
    /// Largest distance of the centre from the closed form [`archimedes_centre`]
    worst: f64,
    /// Highest centre height over the whole run
    highest: f64,
}

fn settle(s: f64, rho_b: f64, side: f64) -> Settled {
    let trace = drop_trace(s, rho_b, side, 240, DampingRate::NONE);
    let last = &trace[180..];
    let expected = archimedes_centre(rho_b, side);
    Settled {
        mean: last.iter().map(|f| f.0).sum::<f64>() / last.len() as f64,
        worst: last
            .iter()
            .map(|f| (f.0 - expected).abs())
            .fold(0.0, f64::max),
        highest: trace.iter().map(|f| f.0).fold(f64::MIN, f64::max),
    }
}

/// The same drop over `frames` frames of 1/60 s: per frame, (centre height, kinetic
/// energy of the box in J)
fn drop_trace(s: f64, rho_b: f64, side: f64, frames: usize, rate: DampingRate) -> Vec<(f64, f64)> {
    let (w, top) = (0.8, 0.4);
    let sf = fx(s);
    let h = sf * Fix128::from_int(2);
    let cfg = FluidConfig {
        rest_spacing: sf,
        kernel_radius: h,
        rest_density: fx(RHO0),
        particle_mass: FluidConfig::lattice_mass(fx(RHO0), h, sf),
        damping_rate: rate,
        ..FluidConfig::default()
    };
    let (nx, ny) = ((w / s).round() as i64, (top / s).round() as i64);
    let mut pts = Vec::new();
    for i in 0..nx {
        for j in 0..ny {
            for k in 0..nx {
                let at = |n: i64| (n as f64 + 0.5) * s;
                pts.push(v(at(i), at(j), at(k)));
            }
        }
    }
    let fluid =
        Fluid::new(pts, cfg).with_boundary(Fluid::box_boundary(Vec3Fix::ZERO, v(w, 1.2, w), sf, 2));
    let dt = Fix128::from_ratio(1, 60);
    let mut world = world(1, cfg.gravity);
    let mass = fx(rho_b * side * side * side);
    let body = world.add_body(RigidBody::new(v(w / 2.0, top + side, w / 2.0), mass));
    let reach = side / 2.0 + 2.0 * s + 0.1;
    let mut resident = FluidParticipant::new(fluid).expect("resident");
    resident
        .couple(
            world.body_stable_id(body).expect("id"),
            body_box(side / 2.0),
            v(-reach, -reach, -reach),
            v(reach, reach, reach),
        )
        .expect("coupled");
    world
        .add_participant(Box::new(resident))
        .expect("registered");
    let m = rho_b * side * side * side;
    let mut trace = Vec::with_capacity(frames);
    for frame in 0..frames {
        assert_eq!(world.step(dt), Ok(()), "frame {frame}");
        assert_eq!(world.fault(), None, "frame {frame}");
        let b = &world.bodies[body];
        let (vx, vy, vz) = (
            b.velocity.x.to_f64(),
            b.velocity.y.to_f64(),
            b.velocity.z.to_f64(),
        );
        trace.push((
            b.position.y.to_f64(),
            0.5 * m * (vx * vx + vy * vy + vz * vz),
        ));
    }
    trace
}

/// measurement probe for item 21 (cause of the floating-height bias): a box of side 0.2 m
/// held still with its bottom `F_D` below the 0.4 m fill height, at spacing `F_S`, the water
/// filling the tank around it. Prints the vertical force the water exerts on the box
/// (mean over frames 120-180, after the start-up) against rho0 g V_sub, with the surface
/// height taken from the water volume (particle count x s^3, which is the volume the
/// lattice holds at rest density), and the fluid particles' mean and largest density
/// error rho/rho0 - 1 over the same frames
#[test]
#[ignore = "manual: measurement probe, run with F_S and F_D set, --ignored --nocapture"]
fn diagnostic_static_buoyancy_ratio() {
    let s: f64 = std::env::var("F_S").expect("F_S").parse().expect("F_S");
    let d: f64 = std::env::var("F_D").expect("F_D").parse().expect("F_D");
    let (w, top, a) = (0.8, 0.4, 0.2);
    let sf = fx(s);
    let h = sf * Fix128::from_int(2);
    let cfg = FluidConfig {
        rest_spacing: sf,
        kernel_radius: h,
        rest_density: fx(RHO0),
        particle_mass: FluidConfig::lattice_mass(fx(RHO0), h, sf),
        ..FluidConfig::default()
    };
    let bottom = top - d;
    let (cx, cy, cz) = (w / 2.0, bottom + a / 2.0, w / 2.0);
    let (nx, ny) = ((w / s).round() as i64, (top / s).round() as i64);
    let mut pts = Vec::new();
    for i in 0..nx {
        for j in 0..ny {
            for k in 0..nx {
                let at = |n: i64| (n as f64 + 0.5) * s;
                let (x, y, z) = (at(i), at(j), at(k));
                let inside = (x - cx).abs() < a / 2.0
                    && (y - cy).abs() < a / 2.0
                    && (z - cz).abs() < a / 2.0;
                if !inside {
                    pts.push(v(x, y, z));
                }
            }
        }
    }
    let n = pts.len();
    let mut solid = body_box(a / 2.0);
    solid.position = v(cx, cy, cz);
    let reach = a / 2.0 + 2.0 * s + 0.1;
    let mut fluid = Fluid::new(pts, cfg)
        .with_boundary(Fluid::box_boundary(Vec3Fix::ZERO, v(w, 1.2, w), sf, 2))
        .with_sdf_body(
            solid,
            v(cx - reach, cy - reach, cz - reach),
            v(cx + reach, cy + reach, cz + reach),
        )
        .expect("the solid has no walls");
    let dt = Fix128::from_ratio(1, 60);
    let (mut fy, mut mean_err, mut max_err) = (0.0, 0.0, 0.0_f64);
    // the vertical force split by where the particle sits: below the bottom face, beside the
    // box under the water line band, and in the water line band (within a kernel radius of
    // the fill height) beside the box
    let (mut below, mut side, mut rim) = (0.0, 0.0, 0.0);
    let band = 2.0 * s;
    for frame in 0..180 {
        fluid.step(dt).expect("no solid of this fluid has walls");
        if frame >= 120 {
            fy += fluid.body_forces()[0].y.to_f64() / 60.0;
            for (i, f) in fluid.body_particle_forces().iter().enumerate().take(n) {
                let y = fluid.positions[i].y.to_f64();
                let fy_i = f.y.to_f64() / 60.0;
                if y < bottom {
                    below += fy_i;
                } else if y > top - band {
                    rim += fy_i;
                } else {
                    side += fy_i;
                }
            }
            let errs: Vec<f64> = fluid.densities[..n]
                .iter()
                .map(|r| r.to_f64() / RHO0 - 1.0)
                .collect();
            mean_err += errs.iter().sum::<f64>() / n as f64 / 60.0;
            max_err = errs.iter().fold(max_err, |m, e| m.max(e.abs()));
        }
    }
    // the surface from the water volume: n s^3 = w^2 H - a^2 (H - bottom) while the box crosses it
    let water = n as f64 * s * s * s;
    let surface = (water - a * a * bottom) / (w * w - a * a);
    let v_sub = a * a * (surface - bottom);
    let expect = RHO0 * 9.81 * v_sub;
    eprintln!(
        "STATIC spacing={s} draft={d} surface={surface:.5} force_y={fy:.4} rho0_g_vsub={expect:.4} ratio={:.5} density_err_mean={mean_err:.5} density_err_max={max_err:.5}",
        fy / expect
    );
    eprintln!(
        "FACES spacing={s} draft={d} below={below:.4} side={side:.4} rim={rim:.4} sum={:.4} rho0_g_a2_draft={:.4} particles={}",
        below + side + rim,
        RHO0 * 9.81 * a * a * (surface - bottom),
        fluid.body_particle_forces().len()
    );
}

/// measurement probe for item 22 (added-mass limit per kernel radius): the drop at spacing
/// `F_S` and body density `F_RHO` over 600 frames; prints the box's largest kinetic energy
/// over frames 200-400 and 400-600 and the highest centre (above the walls at 1.2 m = left
/// the tank)
#[test]
#[ignore = "manual: measurement probe, run with F_S and F_RHO set, --ignored --nocapture"]
fn diagnostic_added_mass_one() {
    let s: f64 = std::env::var("F_S").expect("F_S").parse().expect("F_S");
    let rho_b: f64 = std::env::var("F_RHO")
        .expect("F_RHO")
        .parse()
        .expect("F_RHO");
    let trace = drop_trace(s, rho_b, 0.2, 600, DampingRate::NONE);
    let window = |a: usize, b: usize| trace[a..b].iter().map(|f| f.1).fold(0.0, f64::max);
    let (early, late) = (window(200, 400), window(400, 600));
    let highest = trace.iter().map(|f| f.0).fold(f64::MIN, f64::max);
    let left = trace.iter().position(|f| f.0 > 1.2);
    eprintln!(
        "ADDED spacing={s} rho_b={rho_b} ke200-400={early:.3e} ke400-600={late:.3e} highest={highest:.4} left={left:?} y600={:.4}",
        trace[599].0
    );
}

/// Closed-form settled centre height of a box of side `a` and density `rho_b` floating on
/// water of density 1000 filling `[0, 0.8]^2 x [0, 0.4]` (Archimedes): the draft is
/// `d = a rho_b / rho_w`, the displaced volume `a^2 d` raises the surface by `a^2 d / A`
/// over the tank's area `A = 0.64 m^2`, and the centre sits `a/2 - d` above the surface
fn archimedes_centre(rho_b: f64, a: f64) -> f64 {
    let draft = a * rho_b / RHO0;
    0.4 + a * a * draft / 0.64 - draft + a / 2.0
}

/// oracle 11 (Archimedes): a box of side 0.2 m and density 500 kg/m^3 dropped onto water of
/// spacing 0.05 m settles (mean over the fourth second) at the closed-form centre height
/// [`archimedes_centre`] = 0.40625 m within half a spacing. The half spacing is not derived:
/// a bias of about 1.3 cm low that does not shrink with the spacing is open (measured
/// 2026-12-14 at spacings 0.1, 0.05 and 0.025 m, see
/// [`the_floating_height_at_spacing_0_025_follows_archimedes_at_density_500`]), so a pass
/// here does not show the floating height is right, only that it is within that band.
/// Measured: 0.39327 m (0.0130 m below). A body the water does not push (no buoyancy)
/// sinks to the floor, 0.3 m below.
#[test]
fn a_box_floats_at_the_archimedes_height() {
    let (s, rho_b, a) = (0.05, 500.0, 0.2);
    let y = settle(s, rho_b, a).mean;
    let expected = archimedes_centre(rho_b, a);
    eprintln!("Archimedes: centre {y:.5} m, closed form {expected:.5} m");
    assert!(
        (y - expected).abs() <= s / 2.0,
        "centre {y} m, closed form {expected} m, half a spacing {}",
        s / 2.0
    );
}

/// The Archimedes table's check: over the whole fourth second the centre at spacing `s` stays
/// within half a spacing of the closed form [`archimedes_centre`]. The worst frame is read,
/// not the mean: a box still bouncing can have its mean on the closed form (see
/// [`a_bouncing_light_box_is_off_the_table`]). The half spacing is a band, not a
/// derived tolerance: the measured centre sits about 1.3 cm low at every spacing (an open
/// bias), so the check passes at 0.1 and 0.05 m and fails at 0.025 m
fn on_the_table(s: f64, y: &Settled) -> bool {
    y.worst <= s / 2.0
}

/// oracle 11 (Archimedes, table): at spacings 0.1 m and 0.05 m, boxes of side 0.2 m and
/// density 500 and 750 kg/m^3 settle within half a spacing of the closed form (1000 is
/// neutral, not floating, so it is not on the table). Only bodies on the stable side of the
/// explicit coupling's added-mass limit are on the table: a lighter body can blow up (see
/// [`a_blown_up_light_box_is_off_the_table`]) and is not refused yet. Measured 2026-12-14: 0.39750 / 0.35220 at
/// 0.1 m, 0.39361 / 0.34829 at 0.05 m (closed form 0.40625 / 0.35938); the slope between
/// the two densities is about 3 % off the closed form at both spacings. The pass is within
/// a band, not a derived tolerance (an open bias of about 1.3 cm low, see
/// [`on_the_table`]); the 0.025 m row is the expected-fail pair below. Prints the table.
#[test]
#[ignore = "runtime: four 4 s floating-box runs, about 12 minutes at the ci-test profile"]
fn the_floating_height_follows_archimedes_over_density_and_spacing() {
    let a = 0.2;
    let mut off = Vec::new();
    for s in [0.1, 0.05] {
        for rho_b in [500.0, 750.0] {
            let y = settle(s, rho_b, a);
            eprintln!(
                "TABLE spacing={s} rho_b={rho_b} centre={:.5} worst={:.5} closed_form={:.5}",
                y.mean,
                y.worst,
                archimedes_centre(rho_b, a)
            );
            if !on_the_table(s, &y) {
                off.push((s, rho_b, y.worst));
            }
        }
    }
    assert!(
        off.is_empty(),
        "centres off the closed form by more than s/2 in the fourth second: {off:?}"
    );
}

/// oracle 11 (Archimedes table, spacing 0.025 m, density 500 kg/m^3): expected to fail
/// until the open bias is fixed. Measured 2026-12-14: 0.393706 m against the closed form
/// 0.40625 m, 0.01254 m low, past half a spacing (0.0125 m). The same offset of about
/// 1.3 cm is there at 0.1 and 0.05 m, so it is not a resolution effect. When the bias is
/// fixed this passes, and the ignore must be removed.
#[test]
#[ignore = "src gap: the floating height sits about 1.3 cm low at every spacing, past half a spacing at 0.025 m; one 4 s run of 16k particles, 31 minutes measured on an x86_64 machine; budget 3000 s"]
fn the_floating_height_at_spacing_0_025_follows_archimedes_at_density_500() {
    let (s, rho_b, a) = (0.025, 500.0, 0.2);
    let y = settle(s, rho_b, a);
    eprintln!(
        "TABLE spacing={s} rho_b={rho_b} centre={:.6} worst={:.6} closed_form={:.6}",
        y.mean,
        y.worst,
        archimedes_centre(rho_b, a)
    );
    assert!(
        on_the_table(s, &y),
        "centre off the closed form by {} m, more than s/2",
        y.worst
    );
}

/// oracle 11 (Archimedes table, spacing 0.025 m, density 750 kg/m^3): expected to fail until
/// the open bias is fixed. Measured 2026-12-14: 0.346121 m against 0.359375 m, 0.01325 m
/// low. See [`the_floating_height_at_spacing_0_025_follows_archimedes_at_density_500`].
#[test]
#[ignore = "src gap: the floating height sits about 1.3 cm low at every spacing, past half a spacing at 0.025 m; one 4 s run of 16k particles, 31 minutes measured on an x86_64 machine; budget 3000 s"]
fn the_floating_height_at_spacing_0_025_follows_archimedes_at_density_750() {
    let (s, rho_b, a) = (0.025, 750.0, 0.2);
    let y = settle(s, rho_b, a);
    eprintln!(
        "TABLE spacing={s} rho_b={rho_b} centre={:.6} worst={:.6} closed_form={:.6}",
        y.mean,
        y.worst,
        archimedes_centre(rho_b, a)
    );
    assert!(
        on_the_table(s, &y),
        "centre off the closed form by {} m, more than s/2",
        y.worst
    );
}

/// The table's check goes red on a body in the added-mass instability: a box of density
/// 200 kg/m^3 at spacing 0.1 m (kernel radius 0.2 m) on undamped water bounces with growing
/// energy and leaves the tank, whose walls end at 1.2 m. Measured 2026-12-15: highest centre
/// 3.286 m, 2.638 m off the closed form in the fourth second
#[test]
fn a_blown_up_light_box_is_off_the_table() {
    let (s, rho_b, a) = (0.1, 200.0, 0.2);
    let y = settle(s, rho_b, a);
    eprintln!(
        "blown up: mean {:.5} m, worst {:.5} m, highest {:.5} m",
        y.mean, y.worst, y.highest
    );
    assert!(
        y.highest > 1.2,
        "the light box must leave the tank: highest {} m",
        y.highest
    );
    assert!(!on_the_table(s, &y), "worst {} m read as on", y.worst);
}

/// The table's check reads every frame, not the mean: a box of density 300 kg/m^3 at spacing
/// 0.1 m on undamped water is still bouncing in the fourth second, with its mean centre on
/// the closed form (measured 2026-12-15: mean 0.012 m off, worst frame 0.107 m off, band
/// 0.05 m). It settles later; the scene is pinned for the check, not as a limit on density
#[test]
fn a_bouncing_light_box_is_off_the_table() {
    let (s, rho_b, a) = (0.1, 300.0, 0.2);
    let y = settle(s, rho_b, a);
    eprintln!("bouncing: mean {:.5} m, worst {:.5} m", y.mean, y.worst);
    assert!(
        (y.mean - archimedes_centre(rho_b, a)).abs() <= s / 2.0,
        "the scene must have its mean inside the band: {} m",
        y.mean
    );
    assert!(!on_the_table(s, &y), "worst {} m read as on", y.worst);
}

/// diagnostic: one settled centre at `F_S` spacing and `F_RHO` body density (the spacing
/// sweep of the 3 % slope bias, not a gate)
#[test]
#[ignore = "manual: diagnostic, one floating-box run at the spacing F_S and density F_RHO"]
fn diagnostic_settle_one() {
    let s: f64 = std::env::var("F_S").expect("F_S").parse().expect("F_S");
    let rho_b: f64 = std::env::var("F_RHO")
        .expect("F_RHO")
        .parse()
        .expect("F_RHO");
    let y = settle(s, rho_b, 0.2);
    eprintln!(
        "SETTLE spacing={s} rho_b={rho_b} centre={:.6} worst={:.6} closed_form={:.6}",
        y.mean,
        y.worst,
        archimedes_centre(rho_b, 0.2)
    );
}

/// Count of water particles deeper than `depth` inside a box of half side `h` centred at
/// `c` and turned about z by the angle whose sine and cosine are `turn` (exact values from
/// the caller), by the closed-form box distance in the box frame (computed here in `f64`,
/// not through the crate's frame transforms)
fn inside(
    positions: &[Vec3Fix],
    c: [f64; 3],
    turn: (f64, f64),
    h: f64,
    depth: f64,
) -> (usize, f64) {
    let (sn, cs) = turn;
    let mut count = 0;
    let mut deepest = 0.0_f64;
    for p in positions {
        let d = [
            p.x.to_f64() - c[0],
            p.y.to_f64() - c[1],
            p.z.to_f64() - c[2],
        ];
        // R^T d for R the turn by `angle` about z
        let local = [cs * d[0] + sn * d[1], -sn * d[0] + cs * d[1], d[2]];
        let q = local.map(|x| x.abs() - h);
        let dist = q[0].max(q[1]).max(q[2]);
        if dist < 0.0 {
            deepest = deepest.max(-dist);
            if -dist > depth {
                count += 1;
            }
        }
    }
    (count, deepest)
}

/// oracle (tilted solid): a box turned 45 degrees about z, held still in the water (a static
/// body at the tank's centre), keeps every particle out of its volume: after each frame the
/// last stage that moves particles inside the solid is the contact, which projects a
/// particle onto the surface along the solid's normal. The closed-form distance of the
/// turned box (here, in f64) then says no particle is deeper than the f32 evaluation
/// allows: the SDF is evaluated in f32 at body-frame coordinates under 1 m, a few f32 ulp
/// (1.2e-7) each, so 1e-5 m is a hundred times that. With the normal read in the world
/// frame instead of turned by the body's rotation (mutant i), a particle at a face is pushed
/// along a direction 45 degrees off its normal and stays about 0.3 of its depth inside.
#[test]
fn a_turned_static_solid_keeps_the_water_out() {
    let (w, top, h) = (0.8, 0.4, 0.1);
    let c = [w / 2.0, 0.2, w / 2.0];
    let angle = core::f64::consts::FRAC_PI_4;
    // sin and cos of 45 degrees
    let turn = (sqrt64(0.5), sqrt64(0.5));
    let pts: Vec<Vec3Fix> = lattice(w, top, None)
        .into_iter()
        .filter(|p| inside(&[*p], c, turn, h + S / 2.0, -1.0).0 == 0)
        .collect();
    let n = pts.len();
    let cfg = config();
    let fluid = Fluid::new(pts, cfg).with_boundary(Fluid::box_boundary(
        Vec3Fix::ZERO,
        v(w, 1.2, w),
        fx(S),
        2,
    ));
    let dt = Fix128::from_ratio(1, 60);
    let mut world = world(1, cfg.gravity);
    let mut solid = RigidBody::new_static(v(c[0], c[1], c[2]));
    solid.rotation = QuatFix::from_axis_angle(Vec3Fix::UNIT_Z, fx(angle));
    let body = world.add_body(solid);
    let reach = h * 2.0 + 2.0 * S;
    let mut resident = FluidParticipant::new(fluid).expect("resident");
    resident
        .couple(
            world.body_stable_id(body).expect("id"),
            body_box(h),
            v(-reach, -reach, -reach),
            v(reach, reach, reach),
        )
        .expect("coupled");
    world
        .add_participant(Box::new(resident))
        .expect("registered");
    let mut deepest = 0.0_f64;
    let mut near = 0usize;
    for frame in 0..60 {
        assert_eq!(world.step(dt), Ok(()), "frame {frame}");
        assert_eq!(world.fault(), None, "frame {frame}");
        let r = read(&world, n);
        let (count, d) = inside(&r.positions, c, turn, h, 1e-5);
        assert_eq!(
            count, 0,
            "frame {frame}: particles inside the turned box, deepest {d:e} m"
        );
        deepest = deepest.max(d);
        // the scene must touch the solid: particles within one spacing of its surface
        near = near.max(inside(&r.positions, c, turn, h + S, -1.0).0);
    }
    eprintln!("turned solid: deepest {deepest:e} m, particles within s of the surface {near}");
    assert!(
        near > 10,
        "the water must reach the solid ({near} particles near it)"
    );
}

/// measurement probe for item 15 (added-mass range): a box of side 0.2 m and density
/// `rho_b` dropped onto the water, 600 frames of 1/60 s at 1 and 2 world substeps; prints
/// the body's largest kinetic energy over frames 200-400 and 400-600 (a rise from the
/// first window to the second is the explicit coupling's added-mass instability) and the
/// first frame the body leaves the tank, if any
#[test]
#[ignore = "manual: measurement probe, twelve 10 s runs, run with --ignored --nocapture"]
fn probe_added_mass_sweep() {
    let (w, top, side) = (0.8, 0.4, 0.2);
    for substeps in [1usize, 2] {
        for rho_b in [100.0, 200.0, 300.0, 500.0, 1000.0, 2000.0] {
            let cfg = config();
            let fluid = Fluid::new(lattice(w, top, None), cfg).with_boundary(Fluid::box_boundary(
                Vec3Fix::ZERO,
                v(w, 1.2, w),
                fx(S),
                2,
            ));
            let dt = Fix128::from_ratio(1, 60);
            let mut world = world(substeps, cfg.gravity);
            let mass = rho_b * side * side * side;
            let body = world.add_body(RigidBody::new(v(w / 2.0, top + side, w / 2.0), fx(mass)));
            let reach = side / 2.0 + 2.0 * S + 0.1;
            let mut resident = FluidParticipant::new(fluid).expect("resident");
            resident
                .couple(
                    world.body_stable_id(body).expect("id"),
                    body_box(side / 2.0),
                    v(-reach, -reach, -reach),
                    v(reach, reach, reach),
                )
                .expect("coupled");
            world
                .add_participant(Box::new(resident))
                .expect("registered");
            let (mut early, mut late) = (0.0_f64, 0.0_f64);
            let mut left = None;
            for frame in 0..600 {
                if world.step(dt).is_err() || world.fault().is_some() {
                    eprintln!("PROBE fault at frame {frame}: {:?}", world.fault());
                    break;
                }
                let b = &world.bodies[body];
                let vel = b.velocity;
                let ke = 0.5
                    * mass
                    * (vel.x.to_f64() * vel.x.to_f64()
                        + vel.y.to_f64() * vel.y.to_f64()
                        + vel.z.to_f64() * vel.z.to_f64());
                if (200..400).contains(&frame) {
                    early = early.max(ke);
                } else if frame >= 400 {
                    late = late.max(ke);
                }
                let p = [
                    b.position.x.to_f64(),
                    b.position.y.to_f64(),
                    b.position.z.to_f64(),
                ];
                if left.is_none()
                    && (p[1] < -0.2
                        || p[1] > 2.0
                        || p[0] < -0.2
                        || p[0] > w + 0.2
                        || p[2] < -0.2
                        || p[2] > w + 0.2)
                {
                    left = Some(frame);
                }
            }
            let y = world.bodies[body].position.y.to_f64();
            eprintln!(
                "PROBE substeps={substeps} rho_b={rho_b} ke200-400={early:.3e} ke400-600={late:.3e} ratio={:.3} y600={y:.4} left={left:?}",
                late / early.max(1e-300)
            );
        }
    }
}

/// `sum_i m (x_i x v_i)` of the water about the world origin and `I w + M c x v` of a body
/// with isotropic inertia `I`, both in `Fix128`
fn angular(
    world: &PhysicsWorld,
    n: usize,
    m: Fix128,
    body: usize,
    mass: Fix128,
    inertia: Fix128,
) -> (Vec3Fix, Vec3Fix) {
    let r = read(world, n);
    let water = r
        .positions
        .iter()
        .zip(&r.velocities)
        .fold(Vec3Fix::ZERO, |a, (x, v)| a + x.cross(*v) * m);
    let b = &world.bodies[body];
    (
        water,
        b.angular_velocity * inertia + b.position.cross(b.velocity * mass),
    )
}

/// oracle (angular momentum, a turned and off-centre body): water with no gravity, no walls,
/// no viscosity, cohesion, vorticity or damping, around a box turned 30 degrees about z,
/// spinning at 4 rad/s about z and moving at 0.3 m/s along x, centred away from the
/// origin. Nothing outside the water and the body acts, so their angular momentum about
/// the world origin changes only by the contact projections' jump `sum m dx x v` (the
/// ledger's `contact_jump`) and by the water's own pairs (`pair_angular`: PBF pairs are
/// central along their predicted positions, not along the positions the step's identity
/// uses; closed form: zero external torque). Frames where the pairs act (the water moving
/// non-uniformly) are counted and must be at least a third of the run. The body's share
/// comes only through the staged torque (about the body's centre) and force, so a torque
/// left out or taken about another point breaks the identity.
///
/// Bound per world substep, per component (N m s): each per-particle momentum rounding of
/// the linear ledger (`ledger_bound`, walls 0) enters with an arm of at most `R` (the
/// largest distance from the origin) in two products of a cross product component:
/// `2 R ledger_bound`; the fluid pairs' corrections are parallel to the pair's separation
/// and the pair term's own sum, per particle, iteration and fluid substep, scales the
/// pair part by `vol relaxation` (two products, apart from the correction's own) and
/// crosses it with `x` (two products): `(m / d) ulp (4 R + 1) n S I`; the test's own `m (x cross v)` rounds two products
/// and one product by `m` per component and particle: `4 n ulp`; the body's `I w` with `I`
/// truncated: `|w| ulp`; the jump, one cross product and one product by `m` per contact,
/// at most `n` contacts per pass and fluid substep: `4 n S CONTACT_PASSES ulp`
/// (`CONTACT_PASSES` = 4, counted here as 4).
#[test]
fn angular_momentum_about_the_origin_is_kept_with_a_turned_off_centre_body() {
    let side = 0.2;
    let h = side / 2.0;
    let c = [0.5, 0.3, 0.4];
    let angle = core::f64::consts::PI / 6.0;
    // sin and cos of 30 degrees
    let turn = (0.5, sqrt64(0.75));
    let cfg = FluidConfig {
        gravity: Vec3Fix::ZERO,
        viscosity: Fix128::ZERO,
        vorticity_strength: Fix128::ZERO,
        surface_tension: Fix128::ZERO,
        damping_rate: DampingRate::NONE,
        ..config()
    };
    let mut pts = Vec::new();
    for i in 0..8 {
        for j in 0..6 {
            for k in 0..7 {
                let p = v(
                    0.1 + (f64::from(i) + 0.5) * S,
                    (f64::from(j) + 0.5) * S,
                    0.05 + (f64::from(k) + 0.5) * S,
                );
                if inside(&[p], c, turn, h + S / 2.0, -1.0).0 == 0 {
                    pts.push(p);
                }
            }
        }
    }
    let n = pts.len();
    let fluid = Fluid::new(pts, cfg);
    let dt = Fix128::from_ratio(1, 60);
    let mut world = world(1, Vec3Fix::ZERO);
    let mass = Fix128::from_int(4);
    // isotropic inertia of a cube, m a^2 / 6 = 2/75 kg m^2
    let inertia = Fix128::from_ratio(2, 75);
    let mut cube = RigidBody::new(v(c[0], c[1], c[2]), mass);
    cube.inv_inertia = v(37.5, 37.5, 37.5);
    cube.rotation = QuatFix::from_axis_angle(Vec3Fix::UNIT_Z, fx(angle));
    cube.angular_velocity = v(0.0, 0.0, 4.0);
    cube.velocity = v(0.3, 0.0, 0.0);
    let body = world.add_body(cube);
    let reach = h * 2.0 + 2.0 * S;
    let mut resident = FluidParticipant::new(fluid).expect("resident");
    resident
        .couple(
            world.body_stable_id(body).expect("id"),
            body_box(h),
            v(-reach, -reach, -reach),
            v(reach, reach, reach),
        )
        .expect("coupled");
    world
        .add_participant(Box::new(resident))
        .expect("registered");
    let m = cfg.particle_mass;
    let mut worst = 0.0_f64;
    let mut spin = 0.0_f64;
    // frames where the water moves non-uniformly, counted from the particle states alone (never
    // from the ledger, whose pair term a mutation may drop): the largest |v_i - v_mean| over the
    // particles exceeds a thousandth of a spacing per frame, 1e-3 S / dt = 3e-3 m/s at S = 0.05 m
    // and dt = 1/60 s; that is 0.3 % of the body's surface speed scale |v| + |w| h sqrt(3) (about
    // 1 m/s here), and the water starts at rest with no gravity, so only the body's push moves it
    let spread_floor = 1e-3 * S / dt.to_f64();
    let mut moving = 0usize;
    for frame in 0..30 {
        let (w0, b0) = angular(&world, n, m, body, mass, inertia);
        let omega0 = world.bodies[body].angular_velocity;
        let vb0 = world.bodies[body].velocity;
        assert_eq!(world.step(dt), Ok(()), "frame {frame}");
        assert_eq!(world.fault(), None, "frame {frame}");
        let (w1, b1) = angular(&world, n, m, body, mass, inertia);
        let ledger = read(&world, n).ledger;
        let (jump, pairs) = (ledger[6], ledger[7]);
        let residual = largest((w1 - w0) + (b1 - b0) - jump - pairs);
        let velocities = read(&world, n).velocities;
        let mean =
            velocities.iter().fold(Vec3Fix::ZERO, |acc, u| acc + *u) / Fix128::from_int(n as i64);
        let spread = velocities
            .iter()
            .map(|u| largest(*u - mean))
            .fold(0.0_f64, f64::max);
        moving += usize::from(spread > spread_floor);
        // the impulse on the body from its state (no gravity here), never the ledger's to_bodies,
        // so a mutation that inflates that term cannot widen this bound
        let to_bodies = largest((world.bodies[body].velocity - vb0) * mass);
        let r_max = read(&world, n)
            .positions
            .iter()
            .map(|x| x.length().to_f64())
            .fold(1.0_f64, f64::max);
        let bound = 2.0
            * r_max
            * ledger_bound(
                n as f64,
                m.to_f64(),
                cfg.iterations as f64,
                cfg.substeps as f64,
                dt.to_f64(),
                0.0,
                1.0,
                4.0,
                to_bodies,
            )
            + (m.to_f64() / (dt.to_f64() / cfg.substeps as f64))
                * ULP
                * (4.0 * r_max + 1.0)
                * n as f64
                * cfg.substeps as f64
                * cfg.iterations as f64
            + 4.0 * n as f64 * ULP
            + 4.0 * n as f64 * cfg.substeps as f64 * 4.0 * ULP
            + 8.0 * ULP;
        spin = spin.max(largest(world.bodies[body].angular_velocity - omega0) * inertia.to_f64());
        eprintln!(
            "frame {frame}: |dL water + body| = {residual:e} N m s, bound {bound:e}, body dL_spin {:e}, |J| {to_bodies:e}",
            largest(world.bodies[body].angular_velocity - omega0) * inertia.to_f64()
        );
        worst = worst.max(residual / bound);
    }
    eprintln!("angular: worst residual / bound {worst:e}, largest spin change {spin:e} N m s, frames with the water moving {moving} of 30");
    // the residual first: a mutation that also breaks a precondition must still die on the identity
    assert!(
        worst <= 1.0,
        "angular momentum residual over its bound: {worst:e} of the bound"
    );
    assert!(
        moving >= 10,
        "the scene must move the water non-uniformly ({moving} frames)"
    );
    assert!(
        spin > 1e-4,
        "the water must turn the body for the identity to say anything ({spin:e})"
    );
}

/// The guard that keeps the staging from faulting after a write: a context whose stable
/// ids do not cover its bodies (here none given) finds no coupled body, so the resident
/// faults with `InvalidState` before the water moves; its state and the force slots are
/// unchanged
#[test]
fn a_context_without_ids_for_its_bodies_faults_before_any_write() {
    use alice_physics_core::world_participant::{ForceAccumulator, Participant, SubstepCtx};
    let mut resident =
        FluidParticipant::new(Fluid::new(lattice(0.4, 0.2, None), config())).expect("resident");
    resident
        .couple(0, body_box(0.1), v(-0.4, -0.4, -0.4), v(0.4, 0.4, 0.4))
        .expect("coupled");
    let mut before = Vec::new();
    resident.write_state(&mut before);
    let bodies = vec![RigidBody::new(v(0.2, 0.1, 0.2), Fix128::from_int(4))];
    let mut forces = ForceAccumulator::new(1);
    let h = Fix128::from_ratio(1, 60);
    let result = {
        let mut ctx = SubstepCtx::new(&bodies, &mut forces, 0, 1, h).expect("one slot per body");
        resident.substep(&mut ctx, h)
    };
    assert_eq!(result, Err(ParticipantFault::InvalidState));
    let mut after = Vec::new();
    resident.write_state(&mut after);
    assert_eq!(before, after, "nothing of the resident changed");
    assert_eq!(forces.force(0), Some(Vec3Fix::ZERO));
    assert_eq!(forces.torque(0), Some(Vec3Fix::ZERO));
}

/// A state written under layout version 1 (six ledger vectors) is refused: by its length,
/// and with the present length but the version field 1 or 2 (2 is this layout, written by
/// water damped by a retention per call), as an invalid value
#[test]
fn an_older_state_version_is_refused() {
    use alice_physics_core::world_participant::{Participant, StateError};
    let fluid = Fluid::new(lattice(0.4, 0.2, None), config());
    let n = fluid.particle_count();
    let resident = FluidParticipant::new(fluid).expect("resident");
    let mut now = Vec::new();
    resident.write_state(&mut now);
    assert_eq!(now.len(), 20 + 8 * 48 + n * 96);
    assert_eq!(resident.check_state(&now), Ok(()));
    // version 1: the same header with six ledger vectors (no contact jump, no pair term)
    let mut v1 = now[..20 + 6 * 48].to_vec();
    v1.extend_from_slice(&now[20 + 8 * 48..]);
    v1[..4].copy_from_slice(&1u32.to_le_bytes());
    assert_eq!(
        resident.check_state(&v1),
        Err(StateError::Length {
            expected: now.len(),
            found: v1.len()
        })
    );
    assert_eq!(now[..4], 3u32.to_le_bytes());
    for old in [1u32, 2] {
        let mut relabelled = now.clone();
        relabelled[..4].copy_from_slice(&old.to_le_bytes());
        assert_eq!(
            resident.check_state(&relabelled),
            Err(StateError::InvalidValue),
            "version {old}"
        );
    }
}

/// diagnostic: the angular identity on the water side alone (a `Fluid` stepped directly,
/// the body's frame held), per frame: the water's change, the angular impulse given to the
/// body about the origin (`c x J + L`), the jump, the residual
#[test]
#[ignore = "diagnostic: prints the water-side angular identity per frame"]
fn diagnostic_water_side_angular_identity() {
    use alice_physics_core::fluid_boundary_map::BodyFrame;
    let (h, c, angle) = (0.1, [0.5, 0.3, 0.4], core::f64::consts::PI / 6.0);
    let turn = (0.5, sqrt64(0.75));
    let cfg = FluidConfig {
        gravity: Vec3Fix::ZERO,
        viscosity: Fix128::ZERO,
        vorticity_strength: Fix128::ZERO,
        surface_tension: Fix128::ZERO,
        damping_rate: DampingRate::NONE,
        ..config()
    };
    let mut pts = Vec::new();
    for i in 0..8 {
        for j in 0..6 {
            for k in 0..7 {
                let p = v(
                    0.1 + (f64::from(i) + 0.5) * S,
                    (f64::from(j) + 0.5) * S,
                    0.05 + (f64::from(k) + 0.5) * S,
                );
                if inside(&[p], c, turn, h + S / 2.0, -1.0).0 == 0 {
                    pts.push(p);
                }
            }
        }
    }
    let reach = h * 2.0 + 2.0 * S;
    let mut fluid = Fluid::new(pts, cfg)
        .with_body_in_frame(
            body_box(h),
            v(-reach, -reach, -reach),
            v(reach, reach, reach),
        )
        .expect("solid");
    let pose = |t: f64| BodyFrame {
        position: v(c[0] + 0.3 * t, c[1], c[2]),
        rotation: QuatFix::from_axis_angle(Vec3Fix::UNIT_Z, fx(angle + 4.0 * t)),
        velocity: v(0.3, 0.0, 0.0),
        angular_velocity: v(0.0, 0.0, 4.0),
    };
    let m = cfg.particle_mass;
    let water = |f: &Fluid| {
        f.positions
            .iter()
            .zip(&f.velocities)
            .fold(Vec3Fix::ZERO, |a, (x, v)| a + x.cross(*v) * m)
    };
    let dt = Fix128::from_ratio(1, 60);
    for frame_no in 0..30 {
        let frame = pose(f64::from(frame_no) / 60.0);
        assert!(fluid.set_body_frame(0, frame));
        let centre = frame.position;
        let l0 = water(&fluid);
        fluid.step(dt).expect("no solid of this fluid has walls");
        let l1 = water(&fluid);
        let j = fluid.body_impulses()[0];
        let l = fluid.body_angular_impulses()[0];
        let given = centre.cross(j) + l;
        let jump = fluid.contact_jump();
        let res = (l1 - l0) + given - jump - fluid.pair_angular();
        eprintln!(
            "DIAG frame {frame_no}: dLw {:+.3e} given {:+.3e} jump {:+.3e} pairs {:+.3e} residual {:+.3e} (z) |J| {:.2e}",
            (l1 - l0).z.to_f64(),
            given.z.to_f64(),
            jump.z.to_f64(),
            fluid.pair_angular().z.to_f64(),
            res.z.to_f64(),
            largest(j)
        );
    }
}

/// diagnostic: the floating box of [`settle`] traced every 10 frames (`F_S` spacing, `F_RHO`
/// body density): centre height, vertical speed, angular speed
#[test]
#[ignore = "manual: diagnostic, prints a floating-box trace"]
fn diagnostic_settle_trace() {
    let s: f64 = std::env::var("F_S").expect("F_S").parse().expect("F_S");
    let rho_b: f64 = std::env::var("F_RHO")
        .expect("F_RHO")
        .parse()
        .expect("F_RHO");
    let (w, top, side) = (0.8, 0.4, 0.2);
    let sf = fx(s);
    let h = sf * Fix128::from_int(2);
    let cfg = FluidConfig {
        rest_spacing: sf,
        kernel_radius: h,
        rest_density: fx(RHO0),
        particle_mass: FluidConfig::lattice_mass(fx(RHO0), h, sf),
        ..FluidConfig::default()
    };
    let (nx, ny) = ((w / s).round() as i64, (top / s).round() as i64);
    let mut pts = Vec::new();
    for i in 0..nx {
        for j in 0..ny {
            for k in 0..nx {
                let at = |n: i64| (n as f64 + 0.5) * s;
                pts.push(v(at(i), at(j), at(k)));
            }
        }
    }
    let fluid =
        Fluid::new(pts, cfg).with_boundary(Fluid::box_boundary(Vec3Fix::ZERO, v(w, 1.2, w), sf, 2));
    let dt = Fix128::from_ratio(1, 60);
    let mut world = world(1, cfg.gravity);
    let body = world.add_body(RigidBody::new(
        v(w / 2.0, top + side, w / 2.0),
        fx(rho_b * side * side * side),
    ));
    let reach = side / 2.0 + 2.0 * s + 0.1;
    let mut resident = FluidParticipant::new(fluid).expect("resident");
    resident
        .couple(
            world.body_stable_id(body).expect("id"),
            body_box(side / 2.0),
            v(-reach, -reach, -reach),
            v(reach, reach, reach),
        )
        .expect("coupled");
    world
        .add_participant(Box::new(resident))
        .expect("registered");
    for frame in 0..240 {
        let stepped = world.step(dt);
        let b = &world.bodies[body];
        if frame % 10 == 0 || stepped.is_err() || world.fault().is_some() {
            eprintln!(
                "TRACE frame {frame}: y {:.4} vy {:+.4} |w| {:.4} fault {:?}",
                b.position.y.to_f64(),
                b.velocity.y.to_f64(),
                largest(b.angular_velocity),
                world.fault()
            );
        }
        if world.fault().is_some() {
            break;
        }
    }
}
