//! The ground resistance (`Fluid::set_ground_resistance`): the mean velocity of each connected
//! piece of fluid along a solid that carries it falls by a share `k` a second.
//!
//! oracle: closed forms worked out here, never read from the stage. Loads come from the pushes the
//! solid reports: on a level floor without friction their upright part is the floor's alone. With the solid carrying the
//! whole weight a substep of width `dt` takes the share `s = k dt` of the mean speed after the
//! places have moved, so the speed is `v (1 - k dt)^n` and the whole way `v dt (1 + (1 - s) +
//! (1 - s)^2 + ...) = v / k` for every width. A body is replayed from the pushes and speeds the
//! same scene gives without the stage, one step from the same state. Pieces are counted again
//! over all pairs.
//!
//! Author: Moroya Sakamoto
#![cfg(feature = "std")]
#![allow(
    clippy::disallowed_methods,
    reason = "analytic reference: the closed forms are evaluated in f64, outside the engine"
)]

use alice_physics_core::fluid::{
    Fluid, FluidConfig, FrictionCoefficient, GroundDrag, GroundResistance, PeriodicAxis,
};
use alice_physics_core::fluid_boundary_map::BodyFrame;
use alice_physics_core::math::{Fix128, QuatFix, Vec3Fix};
use alice_physics_core::sdf_collider::{ClosureSdf, SdfCollider, SdfField};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

const G: f64 = 9.81;
/// Kernel radius of the scenes of whole numbers (m)
const H: f64 = 0.2;
/// One unit in the last place of a `Fix128`
const ULP: f64 = 1.0 / 18_446_744_073_709_551_616.0;
/// The fields answer in `f32`: one step of it near 1
const F32_STEP: f64 = 1.0 / 8_388_608.0;

fn fix(x: f64) -> Fix128 {
    Fix128::from_f64(x)
}
fn vec3(x: f64, y: f64, z: f64) -> Vec3Fix {
    Vec3Fix::new(fix(x), fix(y), fix(z))
}
fn f64s(v: Vec3Fix) -> [f64; 3] {
    [v.x.to_f64(), v.y.to_f64(), v.z.to_f64()]
}
fn rate(k: f64) -> GroundResistance {
    GroundResistance::new(fix(k)).expect("not negative")
}
fn sum(v: &[Vec3Fix]) -> Vec3Fix {
    v.iter().fold(Vec3Fix::ZERO, |a, x| a + *x)
}
/// Whether each component of `a - b` is at most `by`
fn near(a: Vec3Fix, b: Vec3Fix, by: f64) -> bool {
    f64s(a - b).iter().all(|c| c.abs() <= by)
}

/// One substep, no term behind the resistance, no damping
fn bare() -> FluidConfig {
    FluidConfig {
        substeps: 1,
        gravity: vec3(0.0, -G, 0.0),
        viscosity: Fix128::ZERO,
        surface_tension: Fix128::ZERO,
        vorticity_strength: Fix128::ZERO,
        ..FluidConfig::default()
    }
}

/// The solid below the plane through the origin, tilted by `degrees` about `z` (downhill `+x`)
fn slope(degrees: f64) -> SdfCollider {
    let (s, c) = degrees.to_radians().sin_cos();
    let n = [s as f32, c as f32];
    SdfCollider::new_static(
        Box::new(ClosureSdf::new(
            move |x, y, _| n[0] * x + n[1] * y,
            move |_, _, _| (n[0], n[1], 0.0),
        )),
        Vec3Fix::ZERO,
        QuatFix::IDENTITY,
    )
    .expect("a field without walls")
}

/// `points` over a floor whose density map covers a small box: a point outside it is held by
/// the contact alone, which reads the field itself
fn on_slope(points: Vec<Vec3Fix>, config: FluidConfig, degrees: f64) -> Fluid {
    Fluid::new(points, config)
        .with_sdf_body(slope(degrees), vec3(-0.9, -0.3, -0.9), vec3(1.5, 0.5, 0.9))
        .expect("the field has no walls")
}
fn on_floor(points: Vec<Vec3Fix>, config: FluidConfig) -> Fluid {
    on_slope(points, config, 0.0)
}

/// `cells` points on the rest lattice from `corner` on, the lowest half a spacing above it
fn block(cells: [i32; 3], corner: [f64; 3], config: &FluidConfig) -> Vec<Vec3Fix> {
    let s = config.rest_spacing.to_f64();
    let at = |k: i32, axis: usize| corner[axis] + (f64::from(k) + 0.5) * s;
    let mut points = Vec::new();
    for x in 0..cells[0] {
        for y in 0..cells[1] {
            for z in 0..cells[2] {
                points.push(vec3(at(x, 0), at(y, 1), at(z, 2)));
            }
        }
    }
    points
}

/// Unequal speeds, the top faster than the foot, the mean `v` along `x`
fn shear(fluid: &mut Fluid, v: f64) {
    for (u, p) in fluid.velocities.iter_mut().zip(&fluid.positions) {
        let p = f64s(*p);
        *u = vec3(v * (0.5 + 2.0 * p[1]), 0.0, 0.3 * v + 0.2 * p[0]);
    }
}

/// The pieces of `points` by comparing all pairs in fixed point: for each its lowest member
fn counted(points: &[Vec3Fix], h: Fix128) -> Vec<usize> {
    let mut name: Vec<usize> = (0..points.len()).collect();
    for i in 0..points.len() {
        for j in 0..i {
            let d = points[i] - points[j];
            if d.length_squared() < h * h && name[i] != name[j] {
                let (keep, gone) = (name[i].min(name[j]), name[i].max(name[j]));
                name.iter_mut()
                    .filter(|n| **n == gone)
                    .for_each(|n| *n = keep);
            }
        }
    }
    name
}
fn how_many(names: &[usize]) -> usize {
    names.iter().enumerate().filter(|(i, n)| i == *n).count()
}

/// What the stage should leave of one step: `off` is the scene after the step without the
/// stage. The particles' forces on solid 0 and their speeds are read there, each piece's change
/// worked out in f64. Per piece: the change of every member, its load, its members.
struct Expected {
    change: [f64; 3],
    load: f64,
    share: f64,
    along: [f64; 3],
    members: Vec<usize>,
}
fn expected(off: &Fluid, k: f64, dt: f64, ground: impl Fn([f64; 3]) -> [f64; 3]) -> Vec<Expected> {
    expected_after(off, 0, k, dt, ground, &vec![[0.0; 3]; off.particle_count()])
}
/// The same for solid `solid`, when the solids before it have changed the particles by `earlier`
fn expected_after(
    off: &Fluid,
    solid: usize,
    k: f64,
    dt: f64,
    ground: impl Fn([f64; 3]) -> [f64; 3],
    earlier: &[[f64; 3]],
) -> Vec<Expected> {
    let names = counted(&off.positions, off.config.kernel_radius);
    let solids = off.body_count();
    let m = off.config.particle_mass.to_f64();
    let g = f64s(off.config.gravity);
    let g = (g[0] * g[0] + g[1] * g[1] + g[2] * g[2]).sqrt();
    let mut out = Vec::new();
    for lowest in 0..names.len() {
        let members: Vec<usize> = (0..names.len()).filter(|&i| names[i] == lowest).collect();
        if members.is_empty() {
            continue;
        }
        let n = members.len() as f64;
        let (mut push, mut u, mut x) = ([0.0; 3], [0.0; 3], [0.0; 3]);
        for &i in &members {
            let f = f64s(off.body_particle_forces()[i * solids + solid]);
            let (v, p) = (f64s(off.velocities[i]), f64s(off.positions[i]));
            for c in 0..3 {
                push[c] -= f[c];
                u[c] += (v[c] + earlier[i][c]) / n;
                x[c] += p[c] / n;
            }
        }
        let size = (push[0] * push[0] + push[1] * push[1] + push[2] * push[2]).sqrt();
        let load = (size / (m * n * g)).min(1.0);
        let w = ground(x);
        let slip = [u[0] - w[0], u[1] - w[1], u[2] - w[2]];
        let mut along = [0.0; 3];
        if size > 0.0 {
            let p = push.map(|c| c / size);
            let into = p[0] * slip[0] + p[1] * slip[1] + p[2] * slip[2];
            for c in 0..3 {
                along[c] = slip[c] - p[c] * into;
            }
        }
        let share = (k * dt * load).min(1.0);
        out.push(Expected {
            change: along.map(|c| -c * share),
            load,
            share,
            along,
            members,
        });
    }
    out
}

/// A state copied into two scenes built alike, with the resistance off and on
fn pair(build: impl Fn() -> Fluid, k: f64) -> (Fluid, Fluid) {
    let (off, mut on) = (build(), build());
    assert!(on.set_ground_resistance(0, rate(k)));
    (off, on)
}
fn copy_state(from: &Fluid, to: &mut Fluid) {
    to.positions.clone_from(&from.positions);
    to.velocities.clone_from(&from.velocities);
}

// ---------------------------------------------------------------------------- one particle

#[test]
fn a_point_loses_the_share_of_every_substep_and_goes_the_way_of_any_width() {
    for k in [2.0, 10.0] {
        for substeps in [1_usize, 2, 4] {
            let config = FluidConfig { substeps, ..bare() };
            let mut fluid = on_floor(vec![Vec3Fix::ZERO], config);
            assert!(fluid.set_ground_resistance(0, rate(k)));
            fluid.velocities[0] = vec3(3.0, 0.0, 0.0);
            let dt = 1.0 / (60.0 * substeps as f64);
            let (mut v, mut way) = (3.0, 0.0);
            // until less than a thousandth of a millimetre is left to go
            let steps = (60.0 * (3.0 / (k * 1e-6)).ln() / k).ceil() as usize + 1;
            for step in 1..=steps {
                fluid.step(Fix128::from_ratio(1, 60)).expect("no walls");
                for _ in 0..substeps {
                    way += v * dt;
                    v *= 1.0 - k * dt;
                }
                let at = f64s(fluid.velocities[0]);
                assert!((at[0] - v).abs() < 1e-12, "step {step}: {} not {v}", at[0]);
                assert!(at[1].abs() < 1e-12 && at[2] == 0.0);
            }
            let went = fluid.positions[0].x.to_f64();
            assert!((went - way).abs() < 1e-10, "{went} not {way}");
            assert!(
                (went - 3.0 / k).abs() < 1.1e-6,
                "k {k}, {substeps} substeps: {went} m, not v / k"
            );
        }
    }
}

#[test]
fn a_point_on_a_slope_comes_to_the_closed_speed() {
    let (k, dt) = (10.0, 1.0 / 60.0);
    for (degrees, mu) in [(10.0_f64, 0.0), (30.0, 0.0), (30.0, 0.2)] {
        let mut fluid = on_slope(vec![Vec3Fix::ZERO], bare(), degrees);
        assert!(fluid.set_ground_resistance(0, rate(k)));
        assert!(
            fluid.set_body_friction(0, FrictionCoefficient::new(fix(mu)).expect("not negative"))
        );
        // the share under the load cos(a): below 1e-12 of the start is left after 300 steps
        for _ in 0..300 {
            fluid.step(Fix128::from_ratio(1, 60)).expect("no walls");
        }
        let (s, c) = degrees.to_radians().sin_cos();
        // u = (u + g (sin a - mu cos a) dt) (1 - k cos a dt)
        let wanted = G * (s / c - mu) / k - G * (s - mu * c) * dt;
        let v = f64s(fluid.velocities[0]);
        let along = v[0] * c - v[1] * s;
        let bound = 40.0 * F32_STEP * wanted.max(1.0);
        assert!(
            (along - wanted).abs() < bound,
            "{degrees} degrees, friction {mu}: {along} not {wanted}"
        );
    }
}

#[test]
fn a_share_above_one_stops_and_does_not_turn_round() {
    // one particle with k dt = 1, exactly
    let config = bare();
    let mut fluid = on_floor(vec![Vec3Fix::ZERO], config);
    assert!(fluid.set_ground_resistance(0, rate(64.0)));
    fluid.velocities[0] = vec3(3.0, 0.0, 0.0);
    fluid.step(Fix128::from_ratio(1, 64)).expect("no walls");
    assert!(near(fluid.velocities[0], Vec3Fix::ZERO, 4.0 * ULP));
    // a body with k dt = 3, and with a rate whose product with the step leaves the number range
    let largest = GroundResistance::new(Fix128::from_int(i64::MAX)).expect("not negative");
    for (resistance, dt) in [
        (rate(192.0), Fix128::from_ratio(1, 64)),
        (largest, Fix128::from_int(4)),
    ] {
        let build = || on_floor(vec![vec3(0.0, 0.0, 0.0), vec3(0.15, 0.0, 0.0)], bare());
        let (mut off, mut on) = (build(), build());
        assert!(on.set_ground_resistance(0, resistance));
        for f in [&mut off, &mut on] {
            f.velocities.fill(vec3(1.0, 0.0, 0.5));
            f.step(dt).expect("no walls");
        }
        let pieces = expected(&off, 0.0, 1.0, |_| [0.0; 3]);
        assert_eq!(pieces.len(), 1);
        assert!(pieces[0].load > 1.0 / 3.0, "a load of {}", pieces[0].load);
        let mean = f64s(sum(&on.velocities));
        assert!(
            mean[0].abs() < 1e-12 && mean[2].abs() < 1e-12,
            "left at {mean:?}"
        );
    }
}

// ---------------------------------------------------------------------------- a body

/// The bound and the way hold for one connected piece, so the scene must stay one: no iterations,
/// hence no push between the particles, and all of them at one height and speed over a level
/// floor get the same sums, which keeps every distance to the last bit. A resistance worked out
/// for each particle alone would pass here;
/// `every_particle_of_a_body_gets_the_change_worked_out_from_its_push` is the one that tells
#[test]
fn a_body_follows_its_pushes_and_never_goes_less_than_v_over_k() {
    for k in [2.0, 10.0] {
        for substeps in [1_usize, 2] {
            let config = FluidConfig {
                substeps,
                iterations: 0,
                ..bare()
            };
            let points = block([4, 1, 4], [0.0; 3], &config);
            let n = points.len() as f64;
            let mut fluid = on_floor(points, config);
            assert!(fluid.set_ground_resistance(0, rate(k)));
            fluid.velocities.fill(vec3(0.6, 0.0, 0.0));
            let dt = 1.0 / 60.0;
            let steps = (60.0 * (600.0_f64).ln() / k * 1.5) as usize;
            let begin = sum(&fluid.positions).x.to_f64() / n;
            let apart = |f: &Fluid| -> Vec<Vec3Fix> {
                f.positions.iter().map(|p| *p - f.positions[0]).collect()
            };
            let at_first = apart(&fluid);
            let weight = n * fluid.config.particle_mass.to_f64() * G;
            let mut wrong = [0.0_f64; 3];
            let mut load_before = 0.0;
            let mut before = sum(&fluid.velocities).x.to_f64() / n;
            let mut lost = 0.0;
            for _ in 0..steps {
                fluid.step(Fix128::from_ratio(1, 60)).expect("no walls");
                let drag = fluid.ground_resistance_impulses()[0];
                let now = sum(&fluid.velocities).x.to_f64() / n;
                let loaded = drag.loaded_time.to_f64();
                assert!((0.0..=dt + ULP).contains(&loaded), "loaded {loaded} s");
                let names = counted(&fluid.positions, fluid.config.kernel_radius);
                assert_eq!(how_many(&names), 1, "the layer came apart");
                assert!(apart(&fluid) == at_first, "a distance changed");
                if substeps == 1 {
                    // one substep, one piece: the share is the rate times the loaded time
                    // that the floor's push gives
                    let load = (fluid.body_forces()[0].y.to_f64().abs() / weight).min(1.0);
                    assert!(
                        (loaded - load * dt).abs() < 1e-12,
                        "{loaded} s, load {load}"
                    );
                    let left = before * (1.0 - k * dt * load);
                    assert!((now - left).abs() < 1e-12, "{now} not {left}");
                    // the same with pushes 1 % larger, without the load, and with the load of the
                    // substep before, must miss
                    wrong[0] = wrong[0].max((now - before * (1.0 - 1.01 * k * dt * load)).abs());
                    wrong[1] = wrong[1].max((now - before * (1.0 - k * dt)).abs());
                    wrong[2] = wrong[2].max((now - before * (1.0 - k * dt * load_before)).abs());
                    load_before = load;
                }
                assert!(now >= before * (1.0 - k * dt) - 1e-12);
                lost += drag.impulse.x.to_f64();
                before = now;
            }
            if substeps == 1 {
                assert!(wrong.iter().all(|w| *w > 1e-6), "{wrong:?}");
            }
            let m = fluid.config.particle_mass.to_f64();
            assert!((lost - 0.6 * m * n + before * m * n).abs() < 1e-9);
            let went = sum(&fluid.positions).x.to_f64() / n - begin;
            // what is still to go at full load is at most before / k
            assert!(
                went + before / k > 0.6 / k - 1e-9,
                "k {k}: {went} m and {before} m/s left"
            );
        }
    }
}

#[test]
fn every_particle_of_a_body_gets_the_change_worked_out_from_its_push() {
    for degrees in [0.0, 20.0] {
        let config = bare();
        let lift = if degrees > 0.0 { 0.12 } else { 0.0 };
        let build = || on_slope(block([4, 3, 3], [0.0, lift, 0.0], &bare()), bare(), degrees);
        let (mut off, mut on) = pair(build, 10.0);
        shear(&mut off, 0.8);
        let mut judged = 0;
        for step in 0..40 {
            copy_state(&off, &mut on);
            for f in [&mut off, &mut on] {
                f.step(Fix128::from_ratio(1, 60)).expect("no walls");
            }
            let pieces = expected(&off, 10.0, 1.0 / 60.0, |_| [0.0; 3]);
            assert_eq!(on.positions, off.positions, "step {step}: a place moved");
            for piece in &pieces {
                let first = piece.members[0];
                let change = on.velocities[first] - off.velocities[first];
                for &i in &piece.members {
                    assert_eq!(on.velocities[i] - off.velocities[i], change);
                }
                let got = f64s(change);
                for c in 0..3 {
                    assert!(
                        (got[c] - piece.change[c]).abs() < 1e-12,
                        "step {step}: {got:?} not {:?}",
                        piece.change
                    );
                }
                judged += usize::from(piece.load > 0.0 && piece.members.len() > 9);
            }
        }
        assert!(judged > 5, "{judged} steps with a push on a body");
        assert_eq!(config.substeps, 1);
    }
}

#[test]
fn nothing_changes_in_the_air_and_the_landing_takes_no_more_than_lying_does() {
    let build = || on_floor(block([3, 3, 3], [0.0, 0.5, 0.0], &bare()), bare());
    let (mut off, mut on) = pair(build, 10.0);
    for f in [&mut off, &mut on] {
        f.velocities.fill(vec3(1.0, 0.0, 0.0));
    }
    let n = off.particle_count() as f64;
    let weight = n * off.config.particle_mass.to_f64() * G;
    let (mut first, mut hardest) = (None, 0.0_f64);
    for step in 0..60 {
        let before = sum(&on.velocities).x.to_f64();
        for f in [&mut off, &mut on] {
            f.step(Fix128::from_ratio(1, 60)).expect("no walls");
        }
        let after = sum(&on.velocities).x.to_f64();
        assert!(after >= before * (1.0 - 10.0 / 60.0) - 1e-11);
        if first.is_none() {
            hardest = hardest.max(off.body_forces()[0].y.to_f64().abs() / weight);
            if off.body_forces()[0] == Vec3Fix::ZERO {
                assert_eq!(
                    (&on.positions, &on.velocities),
                    (&off.positions, &off.velocities)
                );
                assert_eq!(on.pieces(), None, "counted in the air");
                assert_eq!(on.count_pieces(), 1);
            } else {
                assert_ne!(
                    on.velocities, off.velocities,
                    "the first push takes nothing"
                );
                first = Some(step);
            }
        }
        let push = (-(on.body_forces()[0].y))
            .to_f64()
            .max(on.body_forces()[0].y.to_f64());
        hardest = hardest.max(push / weight);
    }
    assert!(first.is_some_and(|s| s > 5), "first push at {first:?}");
    assert!(hardest > 5.0, "the hardest push was {hardest} weights");
}

/// The bodies of the ledgers: over a ground that moves and turns about a centre off the world's
fn turning(spin: f64, corner: [f64; 3]) -> Fluid {
    let frame = BodyFrame {
        position: vec3(0.4, 0.0, -0.2),
        rotation: QuatFix::IDENTITY,
        velocity: vec3(0.25, 0.0, 0.0),
        angular_velocity: vec3(0.0, spin, 0.0),
    };
    let mut fluid = Fluid::new(block([3, 2, 3], corner, &bare()), bare())
        .with_body_in_frame(slope(0.0), vec3(-1.5, -0.3, -1.5), vec3(1.5, 0.4, 1.5))
        .expect("the field has no walls");
    assert!(fluid.set_body_frame(0, frame));
    fluid
}

#[test]
fn the_ledgers_close_with_a_turning_ground() {
    let (mut off, mut on) = pair(|| turning(2.0, [0.9, 0.0, 0.3]), 10.0);
    shear(&mut off, 0.5);
    let dt = Fix128::from_ratio(1, 64);
    let m = off.config.particle_mass;
    let n = off.particle_count();
    let origin = vec3(0.4, 0.0, -0.2);
    let mut taken = 0;
    for _ in 0..20 {
        copy_state(&off, &mut on);
        for f in [&mut off, &mut on] {
            f.step(dt).expect("no walls");
        }
        let drag = on.ground_resistance_impulses()[0];
        let change = on.velocities[0] - off.velocities[0];
        // the impulse is the change of the momentum, turned round: one product a component and
        // piece
        let changes = sum(&on.velocities) - sum(&off.velocities);
        let bound = (n as f64 + 4.0) * 2.0 * ULP;
        assert!(near(drag.impulse, -(changes * m), bound));
        // the solid's whole impulse, the forces of the substep and of each particle carry it
        let (on_total, off_total) = (on.body_impulses()[0], off.body_impulses()[0]);
        assert!(near(on_total - off_total, drag.impulse, bound));
        assert!(near(on.body_forces()[0] * dt, on_total, bound));
        assert!(near(
            sum(on.body_particle_forces()) * dt,
            on_total,
            64.0 * bound
        ));
        assert!(near(
            on.boundary_force() - off.boundary_force(),
            -(on.body_forces()[0] - off.body_forces()[0]),
            bound
        ));
        // about the ground's origin: the sum over the particles, each at its place
        let mut turned = [0.0; 3];
        for (i, x) in on.positions.iter().enumerate() {
            let part = (*x - origin).cross((on.velocities[i] - off.velocities[i]) * m);
            for (t, c) in turned.iter_mut().zip(f64s(part)) {
                *t -= c;
            }
        }
        let got = f64s(on.body_angular_impulses()[0] - off.body_angular_impulses()[0]);
        for c in 0..3 {
            assert!((got[c] - turned[c]).abs() < 1e-12, "{got:?} not {turned:?}");
        }
        // under the contacts, and the viscosity's own entry as it was
        let (a, b) = (on.step_momentum(), off.step_momentum());
        assert_eq!(a.contacts - b.contacts, changes);
        assert_eq!(a.viscosity, b.viscosity);
        taken += usize::from(change != Vec3Fix::ZERO);
    }
    assert!(taken > 5, "{taken} steps with an impulse");
}

#[test]
fn the_ground_takes_a_body_along_and_a_turning_one_by_its_speed_at_the_body() {
    for (spin, corner) in [(0.0, [0.9, 0.0, 0.3]), (1.0, [0.9, 0.0, 0.3])] {
        let (mut off, mut on) = pair(|| turning(spin, corner), 10.0);
        let ground = |x: [f64; 3]| [0.25 + spin * (x[2] + 0.2), 0.0, -spin * (x[0] - 0.4)];
        let mut judged = 0;
        for _ in 0..30 {
            copy_state(&on, &mut off);
            for f in [&mut off, &mut on] {
                f.step(Fix128::from_ratio(1, 60)).expect("no walls");
            }
            for piece in expected(&off, 10.0, 1.0 / 60.0, ground) {
                let i = piece.members[0];
                let got = f64s(on.velocities[i] - off.velocities[i]);
                for c in 0..3 {
                    assert!(
                        (got[c] - piece.change[c]).abs() < 1e-12,
                        "spin {spin}: {got:?} not {:?}",
                        piece.change
                    );
                }
                judged += usize::from(piece.share > 0.0);
            }
            if spin == 0.0 {
                let mean = sum(&on.velocities).x.to_f64() / on.particle_count() as f64;
                assert!(
                    (0.0..=0.25).contains(&mean),
                    "{mean} m/s over a ground at 0.25"
                );
            }
        }
        assert!(judged > 5, "{judged} pieces judged");
    }
}

#[test]
fn seen_from_a_ground_with_a_given_motion_no_energy_is_gained() {
    for degrees in [0.0, 15.0] {
        let lift = if degrees > 0.0 { 0.1 } else { 0.0 };
        let build = || on_slope(block([3, 2, 3], [0.0, lift, 0.0], &bare()), bare(), degrees);
        let (mut off, mut on) = pair(build, 100.0);
        let mut seed = 7_u64;
        for v in &mut off.velocities {
            let mut draw = || {
                seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                (seed >> 40) as f64 / f64::from(1 << 24) - 0.4
            };
            *v = vec3(draw(), 0.0, draw());
        }
        let energy = |f: &Fluid| -> f64 {
            f.velocities
                .iter()
                .map(|v| f64s(*v).iter().map(|c| c * c).sum::<f64>())
                .sum()
        };
        let mut fell = 0;
        for _ in 0..40 {
            copy_state(&off, &mut on);
            for f in [&mut off, &mut on] {
                f.step(Fix128::from_ratio(1, 60)).expect("no walls");
            }
            let (a, b) = (energy(&on), energy(&off));
            assert!(a <= b + 1e-12, "{a} from {b}");
            fell += usize::from(a < b - 1e-9);
        }
        assert!(fell > 5, "the energy fell in {fell} steps");
    }
}

#[test]
fn with_friction_a_body_stays_on_a_gentle_slope_with_and_without_it() {
    let build = || {
        let mut fluid = on_slope(block([3, 1, 3], [0.0, 0.06, 0.0], &bare()), bare(), 10.0);
        let mu = FrictionCoefficient::new(fix(0.5)).expect("not negative");
        assert!(fluid.set_body_friction(0, mu));
        fluid
    };
    let (mut off, mut on) = pair(build, 10.0);
    let mean = |f: &Fluid| sum(&f.positions).x.to_f64() / 9.0;
    for f in [&mut off, &mut on] {
        for _ in 0..180 {
            f.step(Fix128::from_ratio(1, 60)).expect("no walls");
        }
        let early = mean(f);
        for _ in 0..60 {
            f.step(Fix128::from_ratio(1, 60)).expect("no walls");
        }
        // a free slide would go g sin(10 degrees) / 2 = 0.85 m in this second
        assert!((mean(f) - early).abs() < 0.01, "{} m", mean(f) - early);
    }
}

// ---------------------------------------------------------------------------- off

#[test]
fn off_or_on_a_solid_that_is_never_touched_no_bit_changes() {
    for friction in [0.0, 0.5] {
        let build = || {
            let config = FluidConfig {
                gravity: vec3(0.0, -G, 0.0),
                ..FluidConfig::default()
            };
            let mut fluid = on_floor(block([3, 3, 3], [0.0; 3], &config), config);
            let far = SdfCollider::new_static(
                Box::new(ClosureSdf::new(
                    |x, _, _| x + 5.0,
                    |_, _, _| (1.0, 0.0, 0.0),
                )),
                Vec3Fix::ZERO,
                QuatFix::IDENTITY,
            )
            .expect("a field without walls");
            fluid = fluid
                .with_sdf_body(far, vec3(-5.3, 0.0, 0.0), vec3(-4.7, 0.4, 0.4))
                .expect("the field has no walls");
            let mu = FrictionCoefficient::new(fix(friction)).expect("not negative");
            assert!(fluid.set_body_friction(0, mu));
            shear(&mut fluid, 0.5);
            fluid
        };
        let mut plain = build();
        let mut zero = build();
        let mut far = build();
        assert!(zero.set_ground_resistance(0, GroundResistance::NONE));
        assert!(far.set_ground_resistance(1, rate(10.0)));
        for _ in 0..30 {
            for f in [&mut plain, &mut zero, &mut far] {
                f.step(Fix128::from_ratio(1, 60)).expect("no walls");
            }
            for f in [&zero, &far] {
                assert_eq!(
                    (&f.positions, &f.velocities),
                    (&plain.positions, &plain.velocities)
                );
                assert_eq!(f.body_impulses(), plain.body_impulses());
                assert_eq!(f.step_momentum(), plain.step_momentum());
                assert_eq!(f.ground_resistance_impulses(), [GroundDrag::ZERO; 2]);
                assert_eq!(f.pieces(), None);
            }
        }
    }
}

#[test]
fn asking_for_the_pairs_does_not_change_the_viscosity() {
    for viscosity in [0.0, 0.01, 1.0] {
        let build = || {
            let config = FluidConfig {
                viscosity: fix(viscosity),
                ..bare()
            };
            let mut fluid = on_floor(block([3, 3, 3], [0.0; 3], &config), config);
            // turning about the upright line through the middle: the mean stays 0 but for
            // rounding
            for (v, p) in fluid.velocities.iter_mut().zip(&fluid.positions) {
                let r = *p - vec3(0.15, 0.0, 0.15);
                *v = Vec3Fix::new(r.z, Fix128::ZERO, -r.x);
            }
            fluid
        };
        let (mut off, mut on) = (build(), build());
        let least = GroundResistance::new(Fix128::from_raw(0, 1)).expect("not negative");
        assert!(on.set_ground_resistance(0, least));
        for _ in 0..20 {
            for f in [&mut off, &mut on] {
                f.step(Fix128::from_ratio(1, 60)).expect("no walls");
            }
            assert_eq!(on.velocities, off.velocities);
            assert_eq!(on.step_momentum(), off.step_momentum());
        }
        assert!(on.pieces().is_some(), "the pairs were not asked for");
    }
}

#[test]
fn edges() {
    let refused = GroundResistance::new(-Fix128::from_raw(0, 1)).expect_err("negative");
    assert!(refused.to_string().contains("per second is negative"));
    assert_eq!(GroundResistance::default(), GroundResistance::NONE);
    assert_eq!(rate(2.5).value(), fix(2.5));
    let dt = Fix128::from_ratio(1, 60);

    let mut empty = on_floor(Vec::new(), bare());
    assert!(empty.set_ground_resistance(0, rate(10.0)));
    empty.step(dt).expect("no walls");
    assert_eq!((empty.count_pieces(), empty.pieces()), (0, None));

    // without a mass or a gravity there is no weight, so no share of it is carried
    for (mass, gravity) in [(0.0, -G), (0.2, 0.0)] {
        let build = || {
            let config = FluidConfig {
                particle_mass: fix(mass),
                gravity: vec3(0.0, gravity, 0.0),
                ..bare()
            };
            let mut fluid = on_floor(vec![vec3(0.0, 0.001, 0.0)], config);
            fluid.velocities[0] = vec3(1.0, -1.0, 0.0);
            fluid
        };
        let (mut off, mut on) = pair(build, 10.0);
        for f in [&mut off, &mut on] {
            f.step(dt).expect("no walls");
        }
        assert_eq!(on.velocities, off.velocities);
    }

    // the value belongs to its solid: out of range, set, and kept when the first is removed
    let mut two = on_floor(vec![Vec3Fix::ZERO], bare())
        .with_sdf_body(slope(0.0), vec3(-0.2, -0.3, -0.2), vec3(0.2, 0.3, 0.2))
        .expect("the field has no walls");
    assert!(!two.set_ground_resistance(2, rate(1.0)));
    assert!(two.set_ground_resistance(1, rate(7.0)));
    assert_eq!(two.ground_resistance(0), Some(GroundResistance::NONE));
    assert_eq!(two.ground_resistance(1), Some(rate(7.0)));
    assert_eq!(two.ground_resistance(2), None);
    two.step(dt).expect("no walls");
    assert_eq!(two.ground_resistance_impulses().len(), 2);
    assert!(two.remove_body(0));
    assert_eq!(two.ground_resistance(0), Some(rate(7.0)));
    assert!(two.ground_resistance_impulses().is_empty());
}

// ---------------------------------------------------------------------------- pieces

/// Points 0.15 m apart are one piece at the kernel radius of 0.2 m, 0.6 m apart they are not
fn row(from: f64, count: usize, y: f64) -> Vec<Vec3Fix> {
    (0..count)
        .map(|i| vec3(0.15 * i as f64 + from, y, 0.0))
        .collect()
}

#[test]
fn every_piece_is_slowed_by_itself_and_what_flies_is_not() {
    // two on the ground sliding opposite ways, a body in the air above, and one lost particle
    let build = || {
        let mut points = row(0.0, 3, 0.0);
        points.extend(row(0.9, 2, 0.0));
        points.extend(row(0.0, 4, 0.8));
        points.push(vec3(0.7, 0.8, 0.5));
        let mut fluid = on_floor(points, bare());
        assert!((fluid.config.kernel_radius.to_f64() - H).abs() < 1e-15);
        for (i, v) in fluid.velocities.iter_mut().enumerate() {
            *v = vec3(
                [0.4, 0.4, 0.4, -0.2, -0.2, 1.0, 1.0, 1.0, 1.0, 2.0][i],
                0.0,
                0.0,
            );
        }
        fluid
    };
    let (mut off, mut on) = pair(build, 10.0);
    for step in 0..6 {
        copy_state(&on, &mut off);
        for f in [&mut off, &mut on] {
            f.step(Fix128::from_ratio(1, 60)).expect("no walls");
        }
        assert_eq!(on.velocities[5..], off.velocities[5..], "slowed in the air");
        let pieces = expected(&off, 10.0, 1.0 / 60.0, |_| [0.0; 3]);
        assert_eq!(
            (on.pieces(), on.count_pieces()),
            (Some(4), 4),
            "step {step}"
        );
        assert_eq!(pieces.len(), 4);
        // the parts add up: the pieces' pushes to the solid's force, one rounding a particle
        let n = on.particle_count() as f64;
        let all = sum(off.body_particle_forces());
        assert!(near(all, off.body_forces()[0], n * ULP));
        let mut given = [0.0; 3];
        for piece in &pieces {
            for &i in &piece.members {
                let got = f64s(on.velocities[i] - off.velocities[i]);
                for c in 0..3 {
                    assert!((got[c] - piece.change[c]).abs() < 1e-12);
                    given[c] -= got[c] * on.config.particle_mass.to_f64();
                }
            }
        }
        let drag = on.ground_resistance_impulses()[0];
        for (a, b) in f64s(drag.impulse).iter().zip(given) {
            assert!((a - b).abs() < 1e-12);
        }
        // the time is the largest piece's, here the one in the air: it was not carried
        assert_eq!(drag.loaded_time, Fix128::ZERO);
        assert!(on.velocities[0].x < fix(0.4) && on.velocities[3].x > fix(-0.2));
    }
}

#[test]
fn the_order_of_the_particles_does_not_matter() {
    let mut points = row(0.0, 5, 0.0);
    points.extend(row(1.0, 2, 0.0));
    let build = |order: &[usize]| {
        let mut fluid = on_floor(order.iter().map(|&i| points[i]).collect(), bare());
        for (v, &i) in fluid.velocities.iter_mut().zip(order) {
            *v = vec3(0.1 * i as f64, 0.0, 0.3);
        }
        assert!(fluid.set_ground_resistance(0, rate(10.0)));
        fluid
    };
    // the first row is joined through its middle only when the whole chain has been followed
    let (plain, mixed) = ([0, 1, 2, 3, 4, 5, 6], [4, 5, 0, 6, 3, 1, 2]);
    let (mut a, mut b) = (build(&plain), build(&mixed));
    for _ in 0..10 {
        a.step(Fix128::from_ratio(1, 60)).expect("no walls");
        b.step(Fix128::from_ratio(1, 60)).expect("no walls");
        assert_eq!((a.pieces(), b.pieces()), (Some(2), Some(2)));
        for (slot, &i) in mixed.iter().enumerate() {
            assert_eq!(b.velocities[slot], a.velocities[i]);
            assert_eq!(b.positions[slot], a.positions[i]);
        }
        assert_eq!(
            a.ground_resistance_impulses(),
            b.ground_resistance_impulses()
        );
    }
}

#[test]
fn the_kernel_radius_itself_does_not_connect() {
    let (one, zero) = (Fix128::ONE, Fix128::ZERO);
    // ten steps of the last place below the radius the square is below its square as well
    let less = one - Fix128::from_raw(0, 10);
    let (side, h) = (Fix128::from_ratio(3, 4), Fix128::from_ratio(5, 4));
    for (radius, along, pieces) in [
        (one, Vec3Fix::new(one, zero, zero), 3),
        (one, Vec3Fix::new(less, zero, zero), 2),
        // 3, 4 and 5 quarters, all without a rounding: along one axis the count on request
        // leaves the pair out before it compares a length
        (h, Vec3Fix::new(side, zero, one), 3),
        (h, Vec3Fix::new(side, zero, less), 2),
    ] {
        let config = FluidConfig {
            kernel_radius: radius,
            rest_spacing: Fix128::from_ratio(1, 2),
            gravity: vec3(0.0, -G, 0.0),
            iterations: 0,
            ..bare()
        };
        let points = vec![Vec3Fix::ZERO, along, vec3(-4.0, 0.0, 0.0)];
        let mut fluid = on_floor(points, config);
        assert!(fluid.set_ground_resistance(0, rate(10.0)));
        assert_eq!(fluid.count_pieces(), pieces);
        fluid.step(Fix128::from_ratio(1, 64)).expect("no walls");
        assert_eq!(fluid.pieces(), Some(pieces));
        assert_eq!(fluid.count_pieces(), pieces);
    }
}

/// Nearer than the radius along each axis and farther off in all: two pieces
#[test]
fn a_pair_across_a_diagonal_is_measured_by_its_length() {
    // 0.15 sqrt(2) = 0.212 m, 0.13 sqrt(2) = 0.184 m, the radius is 0.2 m
    for (side, pieces) in [(0.15, 2), (0.13, 1)] {
        for corner in [vec3(side, 0.0, side), vec3(0.0, side, side)] {
            let config = FluidConfig {
                iterations: 0,
                ..bare()
            };
            let mut fluid = on_floor(vec![Vec3Fix::ZERO, corner], config);
            assert!(fluid.set_ground_resistance(0, rate(10.0)));
            assert_eq!(fluid.count_pieces(), pieces);
            fluid.step(Fix128::from_ratio(1, 960)).expect("no walls");
            assert_eq!(
                (fluid.pieces(), fluid.count_pieces()),
                (Some(pieces), pieces)
            );
        }
    }
}

/// A point falls 0.05 m into the floor and is put back, the one above it falls as far: 0.22 m
/// apart before the contact, 0.17 m after it
#[test]
fn the_pairs_are_those_after_the_contact() {
    let config = FluidConfig {
        iterations: 0,
        ..bare()
    };
    let mut fluid = on_floor(vec![Vec3Fix::ZERO, vec3(0.0, 0.22, 0.0)], config);
    assert!(fluid.set_ground_resistance(0, rate(10.0)));
    fluid.velocities.fill(vec3(0.5, -3.0, 0.0));
    assert_eq!(fluid.count_pieces(), 2);
    fluid.step(Fix128::from_ratio(1, 60)).expect("no walls");
    assert_eq!(fluid.pieces(), Some(1));
}

/// Of two pieces of one size the one with the lowest particle number gives the loaded time
#[test]
fn of_two_largest_pieces_the_first_gives_the_loaded_time() {
    for lying_first in [true, false] {
        let (a, b) = if lying_first { (0.0, 0.5) } else { (0.5, 0.0) };
        let mut points = row(0.0, 3, a);
        points.extend(row(0.0, 3, b));
        let mut fluid = on_floor(points, bare());
        assert!(fluid.set_ground_resistance(0, rate(10.0)));
        fluid.step(Fix128::from_ratio(1, 60)).expect("no walls");
        assert_eq!(fluid.pieces(), Some(2));
        let loaded = fluid.ground_resistance_impulses()[0].loaded_time.to_f64();
        // the lying one rests on its floor for the whole step, the other one flies
        let wanted = if lying_first { 1.0 / 60.0 } else { 0.0 };
        assert!(
            (loaded - wanted).abs() < 1e-12,
            "{loaded} s, not {wanted} s"
        );
    }
}

/// A row in a groove of two planes at 30 degrees, both pushing on every particle and both
/// resisting: the second takes its share of the speed the first has left
#[test]
fn two_solids_that_both_carry_a_body_take_their_shares_one_after_the_other() {
    let (rates, dt) = ([10.0, 25.0], 1.0 / 60.0);
    let build = || {
        let points = (0..4)
            .map(|i| vec3(0.0, 0.0, 0.15 * f64::from(i)))
            .collect();
        let config = FluidConfig {
            iterations: 0,
            ..bare()
        };
        let mut fluid = Fluid::new(points, config);
        for degrees in [30.0, -30.0] {
            fluid = fluid
                .with_sdf_body(slope(degrees), vec3(-0.9, -0.3, -0.9), vec3(0.9, 0.5, 1.5))
                .expect("the field has no walls");
        }
        fluid.velocities.fill(vec3(0.0, 0.0, 0.6));
        fluid
    };
    let (mut off, mut on) = (build(), build());
    for (k, r) in rates.iter().enumerate() {
        assert!(on.set_ground_resistance(k, rate(*r)));
    }
    let mut apart = 0.0_f64;
    for step in 0..10 {
        copy_state(&on, &mut off);
        for f in [&mut off, &mut on] {
            f.step(Fix128::from_ratio(1, 60)).expect("no walls");
        }
        let mut change = vec![[0.0; 3]; off.particle_count()];
        let mut at_once = change.clone();
        let none = change.clone();
        for (k, r) in rates.iter().enumerate() {
            let pieces = expected_after(&off, k, *r, dt, |_| [0.0; 3], &change);
            assert_eq!(pieces.len(), 1);
            assert!(
                pieces[0].load > 0.1,
                "step {step}: solid {k} carries nothing"
            );
            for c in &mut change {
                for (c, d) in c.iter_mut().zip(pieces[0].change) {
                    *c += d;
                }
            }
            let part = pieces[0]
                .change
                .map(|c| -c * 4.0 * on.config.particle_mass.to_f64());
            let drag = f64s(on.ground_resistance_impulses()[k].impulse);
            for (a, b) in drag.iter().zip(part) {
                assert!(
                    (a - b).abs() < 1e-12,
                    "step {step}, solid {k}: {drag:?} not {part:?}"
                );
            }
            let alone = expected_after(&off, k, *r, dt, |_| [0.0; 3], &none);
            for c in &mut at_once {
                for (c, d) in c.iter_mut().zip(alone[0].change) {
                    *c += d;
                }
            }
        }
        for i in 0..off.particle_count() {
            let got = f64s(on.velocities[i] - off.velocities[i]);
            for c in 0..3 {
                assert!(
                    (got[c] - change[i][c]).abs() < 1e-12,
                    "step {step}: {got:?} not {:?}",
                    change[i]
                );
            }
            apart = apart.max((got[2] - at_once[i][2]).abs());
        }
    }
    // both shares of the speed before either would be another answer
    assert!(apart > 1e-3, "the order is not seen: {apart} m/s");
}

/// The floor `y = 0`, whose walls lose their clearance once its normal was read
struct RefusedAfterOneContact(Arc<AtomicBool>);
impl SdfField for RefusedAfterOneContact {
    fn distance(&self, _x: f32, y: f32, _z: f32) -> f32 {
        y
    }
    fn normal(&self, _x: f32, _y: f32, _z: f32) -> (f32, f32, f32) {
        self.0.store(true, Ordering::SeqCst);
        (0.0, 1.0, 0.0)
    }
    fn wall_clearance(&self) -> f32 {
        if self.0.load(Ordering::SeqCst) {
            0.0
        } else {
            f32::INFINITY
        }
    }
}
fn on_refused_floor(points: Vec<Vec3Fix>, config: FluidConfig) -> Fluid {
    let read = Arc::new(AtomicBool::new(false));
    let floor = SdfCollider::new_static(
        Box::new(RefusedAfterOneContact(Arc::clone(&read))),
        Vec3Fix::ZERO,
        QuatFix::IDENTITY,
    )
    .expect("clear before its first contact");
    let fluid = Fluid::new(points, config)
        .with_sdf_body(floor, vec3(-0.9, -0.3, -0.9), vec3(1.5, 0.5, 0.9))
        .expect("clear before its first contact");
    // the density map may have asked for normals while it was built
    read.store(false, Ordering::SeqCst);
    fluid
}

#[test]
fn a_refused_solid_slows_by_the_pushes_it_still_gives() {
    // a point, without the density map's push: the contact of the first of two substeps slows
    // it, in the second it falls through and keeps its speed
    let config = FluidConfig {
        substeps: 2,
        iterations: 0,
        ..bare()
    };
    let mut point = on_refused_floor(vec![Vec3Fix::ZERO], config);
    assert!(point.set_ground_resistance(0, rate(12.0)));
    point.velocities[0] = vec3(1.0, 0.0, 0.0);
    assert!(
        point.step(Fix128::from_ratio(1, 60)).is_err(),
        "never refused"
    );
    let v = f64s(point.velocities[0]);
    assert!((v[0] - (1.0 - 12.0 / 120.0)).abs() < 1e-12, "left at {v:?}");
    assert!((v[1] + G / 120.0).abs() < 1e-12, "held at {v:?}");

    // a falling block: one particle has a contact, the density map pushes on the others too
    let build = || {
        let points = block([3, 2, 3], [0.0; 3], &bare());
        let mut fluid = on_refused_floor(points, bare());
        fluid.velocities.fill(vec3(0.6, -3.0, 0.0));
        fluid
    };
    let (mut off, mut on) = pair(build, 10.0);
    for f in [&mut off, &mut on] {
        assert!(f.step(Fix128::from_ratio(1, 60)).is_err(), "never refused");
    }
    let pushed = |f: &Vec3Fix| *f != Vec3Fix::ZERO;
    let pushes = off
        .body_particle_forces()
        .iter()
        .filter(|f| pushed(f))
        .count();
    assert!(pushes > 1, "{pushes} particles pushed");
    let mut slowed = 0;
    for piece in expected(&off, 10.0, 1.0 / 60.0, |_| [0.0; 3]) {
        for &i in &piece.members {
            let got = f64s(on.velocities[i] - off.velocities[i]);
            for (got, wanted) in got.iter().zip(piece.change) {
                assert!((got - wanted).abs() < 1e-12, "{got} not {wanted}");
            }
            slowed += usize::from(piece.share > 0.0);
        }
    }
    assert!(slowed > 1, "{slowed} particles slowed");
}

#[test]
fn a_boundary_particle_joins_nothing_and_a_periodic_face_does() {
    let points = vec![Vec3Fix::ZERO, vec3(0.3, 0.0, 0.0)];
    let mut fluid = on_floor(points, bare()).with_boundary(vec![vec3(0.15, 0.0, 0.0)]);
    assert!(fluid.set_ground_resistance(0, rate(10.0)));
    fluid.step(Fix128::from_ratio(1, 960)).expect("no walls");
    assert_eq!((fluid.pieces(), fluid.count_pieces()), (Some(2), 2));

    let across = |periodic| {
        let config = FluidConfig {
            periodic: [periodic, None, PeriodicAxis::new(fix(-0.5), fix(0.5))],
            ..bare()
        };
        let points = vec![
            vec3(0.05, 0.0, 0.0),
            vec3(0.95, 0.0, 0.0),
            vec3(0.5, 0.0, -0.45),
            vec3(0.5, 0.0, 0.45),
        ];
        let mut fluid = on_floor(points, config);
        assert!(fluid.set_ground_resistance(0, rate(10.0)));
        fluid.step(Fix128::from_ratio(1, 960)).expect("no walls");
        assert_eq!(fluid.pieces(), Some(fluid.count_pieces()));
        fluid.count_pieces()
    };
    assert_eq!(across(PeriodicAxis::new(Fix128::ZERO, Fix128::ONE)), 2);
    assert_eq!(across(None), 3);
}

/// Two rows that part or meet on the ground: the stage's part of the energy in every step
/// around the change of the number, by the formula and never above 0
#[test]
fn parting_and_meeting_adds_no_energy() {
    for (gap, speed, first, last) in [(0.17, 1.0, 1, 2), (0.25, -1.0, 2, 1)] {
        let build = || {
            let mut points = row(0.0, 3, 0.0);
            points.extend(row(0.3 + gap, 3, 0.0));
            let mut fluid = on_floor(
                points,
                FluidConfig {
                    // no pushes between the particles: only the ground acts on the speeds
                    iterations: 0,
                    ..bare()
                },
            );
            for (i, v) in fluid.velocities.iter_mut().enumerate() {
                *v = vec3(if i < 3 { 0.1 } else { 0.1 + speed }, 0.0, 0.2);
            }
            fluid
        };
        let (mut off, mut on) = pair(build, 10.0);
        let mut seen = Vec::new();
        for _ in 0..12 {
            copy_state(&on, &mut off);
            for f in [&mut off, &mut on] {
                f.step(Fix128::from_ratio(1, 60)).expect("no walls");
            }
            let mut wanted = 0.0;
            for piece in expected(&off, 10.0, 1.0 / 60.0, |_| [0.0; 3]) {
                let s = piece.share;
                let along: f64 = piece.along.iter().map(|c| c * c).sum();
                wanted -= piece.members.len() as f64 * s * (2.0 - s) * along / 2.0;
            }
            let energy = |f: &Fluid| -> f64 {
                f.velocities
                    .iter()
                    .map(|v| f64s(*v).iter().map(|c| c * c).sum::<f64>() / 2.0)
                    .sum()
            };
            let got = energy(&on) - energy(&off);
            assert!(
                got <= 0.0 && (got - wanted).abs() < 1e-12,
                "{got} not {wanted}"
            );
            seen.push(on.pieces().expect("they lie on the ground"));
        }
        assert_eq!((seen[0], seen[11]), (first, last), "{seen:?}");
    }
}

#[test]
fn a_step_reports_the_most_pieces_of_its_substeps() {
    // two points that close from 0.24 m to under the radius within one step of four substeps
    let config = FluidConfig {
        substeps: 4,
        iterations: 0,
        ..bare()
    };
    let points = vec![Vec3Fix::ZERO, vec3(0.24, 0.0, 0.0)];
    let mut fluid = on_floor(points, config);
    assert!(fluid.set_ground_resistance(0, rate(0.01)));
    fluid.velocities[1] = vec3(-4.0, 0.0, 0.0);
    fluid.step(Fix128::from_ratio(1, 60)).expect("no walls");
    assert_eq!(fluid.count_pieces(), 1);
    assert_eq!(fluid.pieces(), Some(2));
}

#[test]
fn one_piece_has_the_bytes_of_the_plain_mean() {
    let build = || on_floor(block([4, 2, 3], [0.0; 3], &bare()), bare());
    let (mut off, mut on) = pair(build, 10.0);
    shear(&mut off, 0.4);
    let dt = Fix128::from_ratio(1, 60);
    let count = Fix128::from_int(off.particle_count() as i64);
    let (mut full, mut part) = (0, 0);
    for step in 0..30 {
        copy_state(&off, &mut on);
        for f in [&mut off, &mut on] {
            f.step(dt).expect("no walls");
        }
        let push = -sum(off.body_particle_forces());
        // nothing holds the body together: a particle may leave it, and then it is not one piece
        if push == Vec3Fix::ZERO
            || how_many(&counted(&off.positions, off.config.kernel_radius)) != 1
        {
            continue;
        }
        assert_eq!(on.pieces(), Some(1), "step {step}");
        // the whole body at once, by the formulas of the module: the ground is level, so the
        // push has its only component along y
        assert_eq!((push.x, push.z), (Fix128::ZERO, Fix128::ZERO));
        let weight = off.config.particle_mass * count * off.config.gravity.length();
        let load = if push.y.abs() >= weight {
            full += 1;
            Fix128::ONE
        } else {
            part += 1;
            push.y.abs() / weight
        };
        let all = sum(&off.velocities);
        let share = fix(10.0) * dt * load;
        let change = -(Vec3Fix::new(all.x / count, Fix128::ZERO, all.z / count) * share);
        for (a, b) in on.velocities.iter().zip(&off.velocities) {
            assert_eq!(*a, *b + change, "step {step}");
        }
    }
    assert!(full > 0 && part > 0, "loads: {full} full, {part} in part");
}

/// nothing holds a block together here: its upper layers push the foot outward and it comes apart
#[test]
fn a_block_without_cohesion_comes_apart_and_is_counted_so() {
    let config = bare();
    let mut fluid = on_floor(block([4, 3, 4], [0.0; 3], &config), config);
    assert!(fluid.set_ground_resistance(0, rate(10.0)));
    fluid.velocities.fill(vec3(0.6, 0.0, 0.0));
    assert_eq!(fluid.count_pieces(), 1);
    let (mut most, mut stage) = (0, 0);
    for _ in 0..60 {
        fluid.step(Fix128::from_ratio(1, 60)).expect("no walls");
        let pieces = how_many(&counted(&fluid.positions, fluid.config.kernel_radius));
        assert_eq!(fluid.count_pieces(), pieces);
        if let Some(by_stage) = fluid.pieces() {
            assert_eq!(by_stage, pieces);
            stage = stage.max(by_stage);
        }
        most = most.max(pieces);
    }
    assert!(most > 1 && stage > 1, "{most} pieces, {stage} by the stage");
}

#[test]
fn a_body_is_one_piece_without_any_term_and_without_iterations() {
    for iterations in [0, 4] {
        let config = FluidConfig {
            iterations,
            ..bare()
        };
        let build = || on_floor(row(0.0, 5, 0.0), config);
        let (mut off, mut on) = pair(build, 10.0);
        for f in [&mut off, &mut on] {
            f.velocities.fill(vec3(0.5, 0.0, 0.0));
            f.step(Fix128::from_ratio(1, 60)).expect("no walls");
        }
        assert_eq!((on.pieces(), on.count_pieces()), (Some(1), 1));
        let pieces = expected(&off, 10.0, 1.0 / 60.0, |_| [0.0; 3]);
        for i in 0..5 {
            let got = (on.velocities[i] - off.velocities[i]).x.to_f64();
            assert!((got - pieces[0].change[0]).abs() < 1e-12);
            assert!(got < 0.0);
        }
    }
}

#[test]
fn the_count_on_request_follows_a_hop_and_changes_nothing() {
    for (gap, wanted) in [(0.15, 1), (0.6, 2)] {
        let build = || {
            let mut points = row(0.0, 3, 0.0);
            points.extend(row(0.3 + gap, 3, 0.0));
            let mut fluid = on_floor(points, bare());
            assert!(fluid.set_ground_resistance(0, rate(10.0)));
            fluid.velocities.fill(vec3(0.3, 1.0, 0.0));
            fluid
        };
        let (mut asked, mut left) = (build(), build());
        let (mut flying, mut lying) = (0, 0);
        for _ in 0..30 {
            asked.step(Fix128::from_ratio(1, 60)).expect("no walls");
            left.step(Fix128::from_ratio(1, 60)).expect("no walls");
            let names = counted(&asked.positions, asked.config.kernel_radius);
            assert_eq!(asked.count_pieces(), how_many(&names));
            assert_eq!(asked.count_pieces(), wanted);
            match asked.pieces() {
                None => flying += 1,
                Some(met) => {
                    assert_eq!(met, wanted);
                    lying += 1;
                }
            }
            assert_eq!(
                (&asked.positions, &asked.velocities),
                (&left.positions, &left.velocities)
            );
        }
        assert!(
            flying > 5 && lying > 1,
            "{flying} in the air, {lying} on the ground"
        );
    }
}

/// what lets a piece of one particle be spared its divisions; the expected value is the number itself
#[test]
fn a_division_by_one_gives_every_bit_back() {
    let edges = [
        (0, 0),
        (0, 1),
        (0, u64::MAX),
        (1, 0),
        (i64::MAX, u64::MAX),
        (i64::MIN, 0),
        (i64::MIN, 1),
        (-1, 0),
        (-1, u64::MAX),
    ];
    let mut spread = 0x9E37_79B9_7F4A_7C15_u64;
    let drawn = (0..4000).map(|_| {
        let mut next = || {
            spread ^= spread << 13;
            spread ^= spread >> 7;
            spread ^= spread << 17;
            spread
        };
        // every size from the last bit up to the whole range, both signs
        let (hi, lo) = (next() as i64, next());
        (hi >> (next() % 64), lo)
    });
    let mut negative = 0;
    for (hi, lo) in edges.into_iter().chain(drawn) {
        let x = Fix128::from_raw(hi, lo);
        assert_eq!(x / Fix128::ONE, x, "{hi} {lo}");
        negative += usize::from(hi < 0);
    }
    assert!(negative > 1000, "{negative} below zero");
}
