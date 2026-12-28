//! Time of impact of two moving spheres at every size the numbers can hold
//! ([`alice_physics_core::ccd::sphere_sphere_toi`]), alone and through
//! `PhysicsWorld::step` with continuous collision on.
//!
//! The expected values are not taken from the code under test:
//!
//! - the world scenes are free flight (`x0 + v t`), a pair on one line with
//!   the textbook rebound as the control, and a small sphere shot at a large
//!   moving one, whose touch and rebound follow from a 28-96-100 triangle;
//! - whether two spheres meet, and when, is decided in [`BigInt`],
//!   integers of any width: with `p` the start offset, `v` the relative
//!   movement and `R` the summed radius, they meet within the step when
//!   `(p·v)² ≥ |v|²(|p|² − R²)`, `p·v < 0`, and either the closest approach or
//!   the end of the step inside `R` lies within it. The inputs are whole
//!   numbers, so no product of the code under test is rounded either and the
//!   two decisions must be equal, grazing paths included;
//! - the remaining scenes are closed forms (`t = (L − R)/d`, `1/2`, `1`).
//!
//! Every comparison is counted and the counts are asserted.

#![cfg(feature = "std")]

use alice_physics_core::ccd::{sphere_sphere_toi, TOI};
use alice_physics_core::material::PhysicsMaterial;
use alice_physics_core::{Fix128, PhysicsConfig, PhysicsWorld, RigidBody, Vec3Fix, WorldCcdConfig};
use num_bigint::BigInt;
use num_traits::Signed;

// ── Scenes ──────────────────────────────────────────────────────────────────

struct Lcg(u64);

impl Lcg {
    fn next(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        self.0 >> 33
    }

    /// A whole number in `[−span, span]`.
    fn whole(&mut self, span: i128) -> i128 {
        let r = (i128::from(self.next()) << 62) | (i128::from(self.next()) << 31);
        (r | i128::from(self.next())) % (2 * span + 1) - span
    }
}

/// Two spheres in whole numbers.
#[derive(Clone, Copy, Debug)]
struct Scene {
    center: [[i128; 3]; 2],
    movement: [[i128; 3]; 2],
    radius: [i128; 2],
}

fn fx(x: i128) -> Fix128 {
    Fix128::from_int(i64::try_from(x).expect("the scene is inside the number range"))
}

fn v3(c: [i128; 3]) -> Vec3Fix {
    Vec3Fix::new(fx(c[0]), fx(c[1]), fx(c[2]))
}

fn toi(s: &Scene) -> Option<TOI> {
    sphere_sphere_toi(
        v3(s.center[0]),
        fx(s.radius[0]),
        v3(s.movement[0]),
        v3(s.center[1]),
        fx(s.radius[1]),
        v3(s.movement[1]),
    )
}

/// What the two spheres of a scene do within the step.
struct Exact {
    /// `|p|² ≤ R²`
    overlapping: bool,
    /// the first touch lies in the step
    meets: bool,
    /// `|v|²`, `−p·v`, `(p·v)² − |v|²(|p|² − R²)`
    a: BigInt,
    closing: BigInt,
    disc: BigInt,
}

fn dot(a: [i128; 3], b: [i128; 3]) -> BigInt {
    (0..3).map(|k| BigInt::from(a[k]) * b[k]).sum()
}

fn exact(s: &Scene) -> Exact {
    let diff = |[a, b]: [[i128; 3]; 2]| [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
    let (p, v) = (diff(s.center), diff(s.movement));
    let r = BigInt::from(s.radius[0] + s.radius[1]);
    let c = dot(p, p) - &r * &r;
    let a = dot(v, v);
    let closing = -dot(p, v);
    let disc = &closing * &closing - &a * &c;
    let overlapping = !c.is_positive();
    // |p + v|² − R² ≤ 0, or the closest approach is not after the end
    let ends_inside = &closing * 2 >= &a + &c;
    let passed = a >= closing;
    let meets =
        overlapping || (closing.is_positive() && !disc.is_negative() && (ends_inside || passed));
    Exact {
        overlapping,
        meets,
        a,
        closing,
        disc,
    }
}

impl Exact {
    /// Whether the first touch is at `q / 2⁶⁴` or later:
    /// `−p·v − |v|² t ≥ √disc`, squared.
    fn not_before(&self, q: i128) -> bool {
        let left: BigInt = (&self.closing << 64) - &self.a * q;
        !left.is_negative() && &left * &left >= (&self.disc << 128)
    }
}

fn raw(x: Fix128) -> i128 {
    (i128::from(x.hi) << 64) | i128::from(x.lo)
}

/// Compare one scene with the exact decision; `(meets, overlapping)`.
fn check(s: &Scene) -> (bool, bool) {
    let want = exact(s);
    let got = toi(s);
    assert_eq!(got.is_some(), want.meets, "{s:?}: {got:?}");
    if let Some(hit) = got {
        let q = raw(hit.t);
        if want.overlapping {
            assert_eq!(q, 0, "{s:?}");
        } else {
            // the root and the quotient are each rounded down once: 2 units
            assert!(want.not_before(q - 2), "{s:?}: too late, t = {:?}", hit.t);
            assert!(!want.not_before(q + 3), "{s:?}: too early, t = {:?}", hit.t);
        }
    }
    (want.meets, want.overlapping)
}

// ── The world step ──────────────────────────────────────────────────────────

/// Radius of a body of the world scenes, in millimetres.
const BODY: i128 = 60;

/// Two spheres of radius 60 mm flying past each other at 900 m/s (450 m/s
/// each), `aside` mm apart, one substep of 1/60 s a step, starting 450 m apart.
fn passing(aside: i128) -> PhysicsWorld {
    let mut w = PhysicsWorld::new(PhysicsConfig {
        substeps: 1,
        gravity: Vec3Fix::ZERO,
        damping_rate: Fix128::ZERO,
        ..PhysicsConfig::default()
    });
    w.set_continuous_collision(WorldCcdConfig::on());
    for (at, speed) in [([-225_000, 0, 0], 450_000), ([225_000, aside, 0], -450_000)] {
        let mut b = RigidBody::new_dynamic(v3(at), Fix128::ONE);
        b.velocity = v3([speed, 0, 0]);
        w.add_body_with_radius(b, fx(BODY));
    }
    let half_bouncy = w.material_table.register(PhysicsMaterial::new(
        1,
        Fix128::ZERO,
        Fix128::from_ratio(1, 2),
    ));
    w.set_body_material(0, half_bouncy);
    w.set_body_material(1, half_bouncy);
    w
}

/// Bodies that pass 107 to 140 m from each other fly straight on: each place
/// is `x0 + v t`, the velocities stay and there is no contact.
// covers: COV-RIGID-074
#[test]
fn bodies_passing_a_hundred_metres_apart_fly_straight_on() {
    let h = Fix128::from_ratio(1, 60);
    let mut swept = 0;
    let mut places = 0;
    for aside in [107_000, 113_333, 120_000, 126_667, 133_333, 140_000] {
        let mut w = passing(aside);
        // 450 m at 15 m a step: they are abreast after 30 and apart after 60
        for step in 1..=60i32 {
            let before = [w.bodies[0].position, w.bodies[1].position];
            w.step(h).expect("nothing in this scene is refused");
            let travelled = f64::from(step) * 7500.0;
            for (k, (x0, y, sign)) in [(-225_000.0, 0, 1.0), (225_000.0, aside, -1.0)]
                .into_iter()
                .enumerate()
            {
                let b = &w.bodies[k];
                let off = [
                    b.position.x.to_f64() - (x0 + sign * travelled),
                    (b.position.y - fx(y)).to_f64(),
                    b.position.z.to_f64(),
                ];
                assert!(
                    off.iter().all(|e| e.abs() < 1e-6),
                    "{aside} mm aside, step {step}, body {k}: off its line by {off:?}"
                );
                let dv = [
                    b.velocity.x.to_f64() - sign * 450_000.0,
                    b.velocity.y.to_f64(),
                    b.velocity.z.to_f64(),
                ];
                assert!(
                    dv.iter().all(|e| e.abs() < 1e-6),
                    "{aside} mm aside, step {step}, body {k}: velocity changed by {dv:?}"
                );
                places += 1;
                // the body moved more than its radius: it was swept
                if (b.position - before[k]).x.abs() > fx(BODY) {
                    swept += 1;
                }
            }
            assert!(
                w.contact_events().is_empty(),
                "{aside} mm aside, step {step}"
            );
        }
    }
    assert_eq!((places, swept), (720, 720));
}

/// The control: the same two bodies on one line meet, and equal masses with
/// `e = 1/2` each go back at half their speed.
// covers: COV-RIGID-074
#[test]
fn the_same_bodies_on_one_line_bounce_off_each_other() {
    let mut w = passing(0);
    for _ in 0..60 {
        w.step(Fix128::from_ratio(1, 60))
            .expect("nothing in this scene is refused");
    }
    let (a, b) = (w.bodies[0].velocity.x, w.bodies[1].velocity.x);
    assert!((a.to_f64() + 225_000.0).abs() < 1e-3, "{a:?}");
    assert!((b.to_f64() - 225_000.0).abs() < 1e-3, "{b:?}");
}

/// Start, movement in one substep and radius of a small sphere and of a large
/// one that moves too, with masses 1 and 4, `e = 1/2`, no friction and no
/// rotation (the inverse inertias are 0: only the centres move). One substep of
/// 1/64 s, so a speed is 64 times a movement.
fn shot(small: [[i128; 3]; 2], large: [[i128; 3]; 2]) -> PhysicsWorld {
    let mut w = PhysicsWorld::new(PhysicsConfig {
        substeps: 1,
        gravity: Vec3Fix::ZERO,
        damping_rate: Fix128::ZERO,
        ..PhysicsConfig::default()
    });
    w.set_continuous_collision(WorldCcdConfig::on());
    let half_bouncy = w.material_table.register(PhysicsMaterial::new(
        1,
        Fix128::ZERO,
        Fix128::from_ratio(1, 2),
    ));
    for ([at, movement], radius, mass) in [(small, BODY, 1), (large, 100_000 - BODY, 4)] {
        let mut b = RigidBody::new_dynamic(v3(at), Fix128::from_int(mass));
        b.velocity = v3(movement.map(|x| 64 * x));
        let i = w.add_body_with_radius(b, fx(radius));
        w.bodies[i].inv_inertia = Vec3Fix::ZERO;
        w.set_body_material(i, half_bouncy);
    }
    w.step(Fix128::from_ratio(1, 64))
        .expect("nothing in this scene is refused");
    w
}

/// The one contact of a [`shot`] touches at `point` with the normal `n`
/// (toward the small sphere), the spheres stay outside each other, and the
/// rebound is the impulse `J = (1 + e) u m₁m₂/(m₁ + m₂)` along `n` for the
/// closing speed `u`, to a millionth of `u` (what the velocity stage leaves).
fn assert_rebound(w: &PhysicsWorld, before: [[f64; 3]; 2], n: [f64; 3], point: [f64; 3]) {
    let of = |v: Vec3Fix| [v.x.to_f64(), v.y.to_f64(), v.z.to_f64()];
    let dot = |a: [f64; 3], b: [f64; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    let near = |got: [f64; 3], want: [f64; 3], tol: f64, what: &str| {
        assert!(
            (0..3).all(|k| (got[k] - want[k]).abs() < tol),
            "{what}: got {got:?}, want {want:?}"
        );
    };
    let events = w.contact_events();
    assert_eq!(events.len(), 1, "{events:?}");
    let e = &events[0];
    let toward_small = if e.body_a == 0 { 1.0 } else { -1.0 };
    near(of(e.normal).map(|x| toward_small * x), n, 1e-9, "normal");
    near(of(e.point), point, 1e-6, "place of the touch");

    let apart = of(w.bodies[0].position - w.bodies[1].position);
    let distance = dot(apart, apart).sqrt();
    assert!(distance > 100_000.0 - 1e-3, "{distance} apart");

    let closing = dot(before[1], n) - dot(before[0], n);
    let impulse = 1.5 * closing * 0.8;
    for (k, share) in [(0, 1.0), (1, -0.25)] {
        let want = [0, 1, 2].map(|x| before[k][x] + share * impulse * n[x]);
        near(
            of(w.bodies[k].velocity),
            want,
            closing * 1e-6,
            "velocity after",
        );
    }
}

/// A small sphere crosses a chord of the summed radius of 100 m within one
/// substep of 64 m relative movement: 96 m beside the centre the chord is
/// 56 m long, and it starts 4 m before it. Without the hit it is out on the
/// far side at the end of the substep and nothing is left to notice it. The
/// discriminant is `(56,000 · 64,000)² = 1.28e19`, past `2⁶³ = 9.2e18`.
// covers: COV-RIGID-074
#[test]
fn a_small_sphere_does_not_cross_a_large_moving_one_unseen() {
    let w = shot(
        [[-32_000, 96_000, 0], [60_000, 0, 0]],
        [[0; 3], [-4_000, 0, 0]],
    );
    // 4,000 of 64,000: t = 1/16, the small centre at -28,250, the large at -250
    assert_rebound(
        &w,
        [[3_840_000.0, 0.0, 0.0], [-256_000.0, 0.0, 0.0]],
        [-0.28, 0.96, 0.0],
        [-28_250.0 + 0.28 * 60.0, 96_000.0 - 0.96 * 60.0, 0.0],
    );
}

/// Head-on at 20 m a substep: the surfaces meet half way.
// covers: COV-RIGID-074
#[test]
fn a_small_sphere_meets_a_large_moving_one_head_on_half_way() {
    let w = shot([[-110_000, 0, 0], [16_000, 0, 0]], [[0; 3], [-4_000, 0, 0]]);
    assert_rebound(
        &w,
        [[1_024_000.0, 0.0, 0.0], [-256_000.0, 0.0, 0.0]],
        [-1.0, 0.0, 0.0],
        [-102_000.0 + 60.0, 0.0, 0.0],
    );
}

// ── Against the wide integers ───────────────────────────────────────────────

/// Random pairs at sizes from 8 to 2⁶⁰, aimed so that hits, misses, near
/// passes and overlaps all occur, each body carrying part of the movement.
#[test]
fn random_pairs_of_every_size_meet_exactly_when_they_should() {
    let mut rng = Lcg(2024);
    let mut extremes = 0;
    for size in [3u32, 7, 10, 14, 17, 20, 27, 29, 30, 31, 32, 34, 40, 50, 60] {
        let (mut hits, mut misses, mut overlaps) = (0, 0, 0);
        for _ in 0..400 {
            let reach = 1i128 << (rng.next() % u64::from(size));
            let radius = [1 + rng.whole(reach).abs(), 1 + rng.whole(reach).abs()];
            let r = radius[0] + radius[1];
            let v = [0; 3].map(|_: i128| rng.whole((1 << size) / 8) * 8);
            // the offset `near` is reached at the time `k / 8`
            let near = [0; 3].map(|_: i128| rng.whole(r));
            let k = i128::from(rng.next() % 10);
            let p = [0, 1, 2].map(|x| near[x] - v[x] / 8 * k);
            let a = [0; 3].map(|_: i128| rng.whole(1 << size));
            let va = [0; 3].map(|_: i128| rng.whole(1 << size));
            let (meets, overlapping) = check(&Scene {
                center: [a, [0, 1, 2].map(|x| a[x] + p[x])],
                movement: [va, [0, 1, 2].map(|x| va[x] + v[x])],
                radius,
            });
            match (meets, overlapping) {
                (true, true) => overlaps += 1,
                (true, false) => hits += 1,
                (false, _) => misses += 1,
            }
        }
        assert!(
            hits >= 40 && misses >= 40,
            "size 2^{size}: {hits} hits, {misses} misses, {overlaps} overlaps"
        );
        extremes += overlaps;
    }
    assert!(extremes >= 40, "{extremes} overlaps");
}

/// Far passes of ordinary bodies: 15 m of movement in millimetres, passed at
/// 1 m to 10 km. None of them meets.
#[test]
fn far_passes_in_millimetres_are_no_hit() {
    let mut rng = Lcg(5);
    let mut compared = 0;
    for aside in [
        1_000i128, 10_000, 107_000, 126_667, 140_000, 1_000_000, 10_000_000,
    ] {
        for _ in 0..500 {
            let along = rng.whole(400_000);
            let (meets, _) = check(&Scene {
                center: [[0; 3], [along, aside, 0]],
                movement: [[7_500, 0, 0], [-7_500, 0, 0]],
                radius: [BODY; 2],
            });
            assert!(!meets);
            compared += 1;
        }
    }
    assert_eq!(compared, 3500);
}

/// A path that touches at one point (perpendicular distance `R`) is a hit
/// half way; one unit farther out it is none.
#[test]
fn a_grazing_path_touches_and_one_unit_farther_out_misses() {
    let half = 1i128 << 63;
    let mut compared = 0;
    for size in [3u32, 10, 20, 30, 31, 32, 45, 60] {
        for r in [2i128, 100, 1 << 20, 1 << 33, 1 << 59] {
            let l = 1i128 << size;
            let scene = |aside: i128| Scene {
                center: [[0; 3], [-l, aside, 0]],
                movement: [[0; 3], [2 * l, 0, 0]],
                radius: [r / 2; 2],
            };
            let hit = toi(&scene(r)).expect("the path touches");
            // the root at a double root of the quadratic is 1/2 exactly
            assert_eq!(raw(hit.t), half, "movement 2^{size}, R {r}");
            assert_eq!(hit.normal, Vec3Fix::UNIT_Y, "movement 2^{size}, R {r}");
            assert_eq!(hit.point, v3([0, r / 2, 0]), "movement 2^{size}, R {r}");
            assert!(toi(&scene(r + 1)).is_none(), "movement 2^{size}, R {r}");
            compared += 1;
        }
    }
    assert_eq!(compared, 40);
}

/// Head-on, `t = (L − R)/d`: the movement brings the surfaces together after
/// exactly half, or exactly all, of the step.
#[test]
fn head_on_at_any_speed_hits_at_the_closed_form_time() {
    let mut compared = 0;
    for d in [
        2i128,
        15_000,
        1_000_000,
        1_000_000_000,
        2_000_000_000,
        4_000_000_000,
        1 << 40,
        1 << 60,
    ] {
        for r in [2i128, 120, 1 << 34] {
            for (gap, want) in [(d / 2, 1i128 << 63), (d, 1 << 64)] {
                let hit = toi(&Scene {
                    center: [[0; 3], [gap + r, 0, 0]],
                    movement: [[0; 3], [-d, 0, 0]],
                    radius: [r / 2; 2],
                })
                .expect("they meet");
                assert!((raw(hit.t) - want).abs() <= 1, "d {d}, R {r}: {:?}", hit.t);
                assert_eq!(hit.normal, Vec3Fix::UNIT_X, "d {d}, R {r}");
                compared += 1;
            }
        }
    }
    assert_eq!(compared, 48);
}

/// The boxes touch in one point only: the spheres meet at the very end of the
/// step, on each axis and side, whichever body moves. One unit short, none.
#[test]
fn a_hit_on_the_edge_of_the_swept_boxes_is_kept() {
    let mut compared = 0;
    for (r, d) in [(120i128, 15_000i128), (2, 1 << 40), (1 << 40, 8)] {
        for axis in 0..3 {
            for side in [1i128, -1] {
                for share in [[0i128, 4], [4, 0], [1, 3]] {
                    let along = |x: i128| {
                        let mut v = [0i128; 3];
                        v[axis] = side * x;
                        v
                    };
                    let scene = |start: i128| Scene {
                        center: [along(7), along(7 + start)],
                        movement: [along(d / 4 * share[0]), along(-d / 4 * share[1])],
                        radius: [r / 2; 2],
                    };
                    let hit = toi(&scene(d + r)).expect("the boxes and the spheres touch");
                    assert_eq!(hit.t, Fix128::ONE);
                    assert_eq!(hit.normal, v3(along(1)));
                    assert!(toi(&scene(d + r + 1)).is_none());
                    compared += 1;
                }
            }
        }
    }
    assert_eq!(compared, 54);
}

/// The start of the step: touching or overlapping is `t = 0` whatever the
/// movement; the squares of the offset alone pass the range from 3.04e9.
#[test]
fn overlap_at_the_start_is_judged_by_distance_at_any_size() {
    let mut compared = 0;
    for r in [2i128, 1000, 1 << 32, 1 << 40, 1 << 61] {
        for movement in [[0i128; 3], [5, 0, 0], [-5, 0, 0]] {
            let scene = |apart: i128| Scene {
                center: [[0; 3], [0, apart, 0]],
                movement: [[0; 3], movement],
                radius: [r / 2; 2],
            };
            for apart in [r / 2, r] {
                let hit = toi(&scene(apart)).expect("they touch at the start");
                assert_eq!(hit.t, Fix128::ZERO);
                assert_eq!(hit.normal, Vec3Fix::UNIT_Y);
                compared += 1;
            }
            assert!(toi(&scene(r + 1)).is_none(), "R {r}, {movement:?}");
        }
    }
    // far apart and nearly still: no overlap, however large the offset
    for apart in [
        3_037_000_500i128,
        3_100_000_000,
        4_294_967_296,
        1 << 45,
        1 << 61,
    ] {
        for movement in [[0i128; 3], [1, 0, 0], [-1, 0, 0]] {
            let got = toi(&Scene {
                center: [[0; 3], [apart, 0, 0]],
                movement: [[0; 3], movement],
                radius: [60; 2],
            });
            assert!(got.is_none(), "{apart} apart, {movement:?}: {got:?}");
            compared += 1;
        }
    }
    assert_eq!(compared, 45);
}

/// Offsets that do not fit the numbers themselves: centres `2⁶³` apart.
#[test]
fn centres_farther_apart_than_the_range_are_judged_exactly() {
    let far = 1i128 << 62;
    let scene = |radius: i128, movement: i128| Scene {
        center: [[-far, 0, 0], [far, 0, 0]],
        movement: [[0; 3], [movement, 0, 0]],
        radius: [radius; 2],
    };
    let touching = toi(&scene(far, 0)).expect("the radii reach");
    assert_eq!(
        (touching.t, touching.normal),
        (Fix128::ZERO, Vec3Fix::UNIT_X)
    );
    assert!(toi(&scene(far - 1, 0)).is_none());
    assert!(toi(&scene(far - 1, 5)).is_none());
    let end = toi(&scene(far - 1, -2)).expect("the movement closes the gap");
    assert_eq!((end.t, end.normal), (Fix128::ONE, Vec3Fix::UNIT_X));
}

// ── The bits of the hits ────────────────────────────────────────────────────

/// The quadratic with plain `Fix128` operators, as it was before its terms
/// were allowed to pass the range.
fn plain_form(p: [Vec3Fix; 2], v: [Vec3Fix; 2], r: [Fix128; 2]) -> Option<TOI> {
    let rel_pos = p[1] - p[0];
    let rel_vel = v[1] - v[0];
    let combined_r = r[0] + r[1];
    let a = rel_vel.dot(rel_vel);
    let b = rel_pos.dot(rel_vel).double();
    let c = rel_pos.dot(rel_pos) - combined_r * combined_r;
    if c <= Fix128::ZERO {
        let normal = rel_pos.normalize();
        return Some(TOI {
            t: Fix128::ZERO,
            point: p[0] + normal * r[0],
            normal,
        });
    }
    if a.is_zero() {
        return None;
    }
    let discriminant = b * b - Fix128::from_int(4) * a * c;
    if discriminant < Fix128::ZERO {
        return None;
    }
    let t = (-b - discriminant.sqrt()) / a.double();
    if t < Fix128::ZERO || t > Fix128::ONE {
        return None;
    }
    let at = [p[0] + v[0] * t, p[1] + v[1] * t];
    let normal = (at[1] - at[0]).normalize();
    Some(TOI {
        t,
        point: at[0] + normal * r[0],
        normal,
    })
}

/// The scene in raw units (`2⁻⁶⁴`), whole numbers again.
fn raw_scene(p: [Vec3Fix; 2], v: [Vec3Fix; 2], r: [Fix128; 2]) -> Scene {
    let raw3 = |v: Vec3Fix| [raw(v.x), raw(v.y), raw(v.z)];
    Scene {
        center: p.map(raw3),
        movement: v.map(raw3),
        radius: r.map(raw),
    }
}

/// How the exact terms of the discriminant `(2 p·v)² − 4|v|²(|p|² − R²)` lie
/// to `±2⁶³`, the range of `Fix128`: `0` both inside, `1` one outside but the
/// difference (and `4|v|²`) inside, `2` the difference or `4|v|²` outside.
fn class_of(exact: &Exact) -> usize {
    // `a` counts in 2⁻¹²⁸, the quarters of the terms in 2⁻²⁵⁶
    let inside = |x: &BigInt, bits: u32| x.abs() < BigInt::from(1) << (61 + bits);
    let closing_sq = &exact.closing * &exact.closing;
    let a_c = &closing_sq - &exact.disc;
    if !inside(&exact.a, 128) || !inside(&exact.disc, 256) {
        2
    } else {
        usize::from(!inside(&closing_sq, 256) || !inside(&a_c, 256))
    }
}

/// Scenes in fractions (every product is rounded). While `4|v|²` and the
/// discriminant are inside the number range the answer has the bits of the
/// plain form, although the two terms of the discriminant wrap from a few tens
/// of thousands of units. Head-on the discriminant is `(2 |v| R)²`: it leaves
/// the range from `|v| R = 1.52e9` (20,000 a step onto a summed radius of
/// 100,000), and there the plain form misses hits or gives them a wrong time.
/// Those scenes are judged by the wide integers and by the distance of the
/// centres instead.
#[test]
fn hits_keep_the_bits_of_the_plain_quadratic() {
    let mut rng = Lcg(99);
    // class × [hit, overlap, miss]
    let mut small = [[0u32; 3]; 3];
    let mut large = [[0u32; 3]; 3];
    let mut plain_was_wrong = 0;
    // (size of offsets and movements, scale of the radii 0.37 and 0.29)
    for (size, scale) in [
        (1i64, 1i64),
        (10, 1),
        (100, 1),
        (15_000, 1),
        (100_000, 1),
        (1_000_000, 1),
        (100_000_000, 1),
        (1_000_000_000, 1),
        (10_000, 50_000),
        (15_000, 150_000),
        (60_000, 150_000),
        (100_000, 30_000),
        (1_000_000, 5_000),
    ] {
        for _ in 0..1500 {
            // a number in (−span, span) with a fraction that is not binary
            let mut part = |span: i64| {
                let n = i64::try_from(rng.next()).expect("31 bits") - (1 << 30);
                Fix128::from_ratio(n, (1 << 30) + 7) * Fix128::from_int(span)
            };
            let mut vec = |span: i64| Vec3Fix::new(part(span), part(span), part(span));
            let r = [37, 29].map(|x| Fix128::from_ratio(x * scale, 100));
            let movement = [vec(size), vec(size)];
            let rel = movement[1] - movement[0];
            // closest offset inside or just outside the summed radius 0.66
            let near = vec(scale) * Fix128::from_ratio(6, 10);
            let a = vec(size);
            let when = part(1).abs();
            let center = [a, a + near - rel * when];

            let truth = exact(&raw_scene(center, movement, r));
            let class = class_of(&truth);
            let plain = plain_form(center, movement, r);
            let got = sphere_sphere_toi(center[0], r[0], movement[0], center[1], r[1], movement[1]);
            if class < 2 {
                assert_eq!(got, plain, "size {size}: {center:?} {movement:?}");
            } else {
                assert_eq!(got.is_some(), truth.meets, "{center:?} {movement:?}");
                plain_was_wrong += u32::from(got != plain);
            }
            let kind = match got {
                Some(h) if h.t.is_zero() => 1,
                Some(h) => {
                    let at = [0, 1].map(|k| center[k] + movement[k] * h.t);
                    let gap = (at[1] - at[0]).length() - (r[0] + r[1]);
                    assert!(
                        gap.to_f64().abs() < 1e-6,
                        "size {size}: {gap:?} off the surface"
                    );
                    0
                }
                None => 2,
            };
            let seen = if scale == 1 { &mut small } else { &mut large };
            seen[class][kind] += 1;
        }
    }
    // radii below 1, and radii of thousands to 100,000
    for seen in [&small, &large] {
        assert!(
            seen.iter().all(|c| c[0] >= 100 && c[2] >= 50) && seen[0][1] >= 50,
            "{seen:?}"
        );
        // in an overlap both terms add up: neither can pass the range alone
        assert_eq!(seen[1][1], 0, "{seen:?}");
    }
    assert!(large[2][1] >= 50, "{large:?}");
    assert!(plain_was_wrong >= 100, "{plain_was_wrong}");
}
