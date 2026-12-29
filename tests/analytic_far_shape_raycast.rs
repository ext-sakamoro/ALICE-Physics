//! Oracle: rays against cylinders, cones, wedges and compound children far from the origin.
//!
//! # What is measured
//!
//! A ray query with an input of 2³⁰ or more advances the ray to the body and, for a body whose
//! own reach is 2²⁸ or more, solves at the scale `2⁻ᵏ`. Both ways have to give the distance of
//! the closed form. Every length below is an integer, so the expected distance is an integer
//! worked out by hand, and none is computed by the crate.
//!
//! The ray starts at the origin and runs along an axis. The body's centre of mass lies `L` along
//! that axis and a stated length beside it. The cone's base is half its half-height below the
//! centre of mass; the wedge's base is a third of its height below.
//!
//! `k` is counted by hand from the reach of the geometry: the bits of `2 · reach + 2` beyond 29.
//!
//! - cylinder `5m + 7m`: `24m + 2`, so 16 at `m = 2⁴⁰` and 32 at `2⁵⁶`
//! - cone `4m + 4m + 2m`: `20m + 2`, so 16 and 32
//! - wedge `18m + 12m + 10m + 2m`: `84m + 2`, so 18 and 34
//! - two children `2²⁹` to each side: `2³⁰` and a little more, so 2
//!
//! A ray down the axis of the cone onto its tip has a double root and is left out.
//!
//! Author: Moroya Sakamoto

use alice_physics_core::box_collider::OrientedBox;
use alice_physics_core::collider::{Capsule, ConvexHull, Sphere};
use alice_physics_core::compound::CompoundShape;
use alice_physics_core::math::{Fix128, QuatFix, Vec3Fix};
use alice_physics_core::shape::Shape;
use alice_physics_core::shape_raycast::{RayFilter, WorldRayHit};
use alice_physics_core::solver::{PhysicsWorld, RigidBody, SolverConfig};

fn int(v: i64) -> Fix128 {
    Fix128::from_int(v)
}

/// `2^e` for `-64 <= e < 63`.
fn pow2(e: i32) -> Fix128 {
    if e >= 0 {
        int(1 << e)
    } else {
        Fix128::from_raw(0, 1 << (64 + e))
    }
}

/// The bits of `2 · reach + 2` beyond 29, counted here and not by the crate.
fn bits_beyond_29(reach: i64) -> u32 {
    (64 - (2 * i128::from(reach) + 2)
        .leading_zeros()
        .saturating_sub(64))
    .saturating_sub(29)
}

/// What the comparisons found: all of them are made before anything fails, so that one run shows
/// every deviation.
#[derive(Default)]
struct Tally {
    compared: u32,
    wrong: Vec<String>,
}

impl Tally {
    fn check(&mut self, ok: bool, what: impl FnOnce() -> String) {
        self.compared += 1;
        if !ok {
            self.wrong.push(what());
        }
    }

    /// The hit is at `t` within `bound` with the normal along `normal`, whose length is the
    /// square root of an integer: each component squared times that integer is the integer
    /// component squared.
    fn hit(
        &mut self,
        tag: &str,
        got: Option<WorldRayHit>,
        t: i64,
        bound: Fix128,
        normal: [i64; 3],
        normal_bound: Fix128,
    ) {
        let Some(h) = got else {
            self.check(false, || format!("{tag}: missed, expected {t}"));
            self.check(false, || format!("{tag}: missed, no normal"));
            return;
        };
        let off = (h.t - int(t)).abs();
        self.check(h.body == Some(0) && off <= bound, || {
            format!(
                "{tag}: t is off by {:e}, allowed {:e}",
                off.to_f64(),
                bound.to_f64()
            )
        });
        let square = normal.iter().map(|n| n * n).sum::<i64>();
        let mut worst = Fix128::ZERO;
        let mut turned = false;
        for (n, want) in [h.normal.x, h.normal.y, h.normal.z].into_iter().zip(normal) {
            // d(n² N) = 2 n N dn and |n| ≤ 1
            let off = (n * n * int(square) - int(want * want)).abs() / int(2 * square);
            turned |= (want > 0 && n <= Fix128::ZERO) || (want < 0 && n >= Fix128::ZERO);
            if off > worst {
                worst = off;
            }
        }
        self.check(!turned && worst <= normal_bound, || {
            format!(
                "{tag}: normal {:?} against {normal:?}, off by {:e}",
                [
                    h.normal.x.to_f64(),
                    h.normal.y.to_f64(),
                    h.normal.z.to_f64()
                ],
                worst.to_f64()
            )
        });
    }

    fn miss(&mut self, tag: &str, got: Option<WorldRayHit>) {
        self.check(got.is_none(), || {
            format!("{tag}: hit at {:?}", got.map(|h| h.t.to_f64()))
        });
    }

    fn finish(&self, expected: u32) {
        assert_eq!(self.compared, expected, "comparisons made");
        assert!(
            self.wrong.is_empty(),
            "{} of {} wrong:\n{}",
            self.wrong.len(),
            self.compared,
            self.wrong.join("\n")
        );
    }
}

fn cast(w: &PhysicsWorld, dir: [i64; 3], max_t: i64) -> Option<WorldRayHit> {
    w.cast_ray(
        Vec3Fix::ZERO,
        Vec3Fix::from_int(dir[0], dir[1], dir[2]),
        int(max_t),
        &RayFilter::default(),
    )
    .expect("no SDF collider in this world has walls")
}

fn world() -> PhysicsWorld {
    PhysicsWorld::new(SolverConfig {
        gravity: Vec3Fix::ZERO,
        ..SolverConfig::default()
    })
}

/// A body of `shape` with its centre of mass `far` along `dir` and `beside` from the ray.
fn shape_world(shape: &Shape, dir: [i64; 3], far: i64, beside: [i64; 3]) -> PhysicsWorld {
    let at = |i: usize| dir[i] * far + beside[i];
    let mut w = world();
    let i = w.add_body_with_radius(
        RigidBody::new(Vec3Fix::from_int(at(0), at(1), at(2)), Fix128::ONE),
        Fix128::ONE,
    );
    assert!(w.set_body_shape(i, shape));
    w
}

/// One ray against a shape: lengths in units of `m`.
struct Row {
    name: &'static str,
    dir: [i64; 3],
    beside: [i64; 3],
    /// where the same ray passes `m` outside the shape
    outside: [i64; 3],
    /// how far before the centre of mass the ray enters
    depth: i64,
    normal: [i64; 3],
}

const fn row(
    name: &'static str,
    dir: [i64; 3],
    beside: [i64; 3],
    outside: [i64; 3],
    depth: i64,
    normal: [i64; 3],
) -> Row {
    Row {
        name,
        dir,
        beside,
        outside,
        depth,
        normal,
    }
}

const CYLINDER: [Row; 6] = [
    row("side +x", [1, 0, 0], [0, 0, 3], [0, 0, 6], 4, [-4, 0, -3]),
    row("side -x", [-1, 0, 0], [0, 0, 3], [0, 8, 0], 4, [4, 0, -3]),
    row("side +z", [0, 0, 1], [3, 0, 0], [6, 0, 0], 4, [-3, 0, -4]),
    row("side -z", [0, 0, -1], [3, 0, 0], [0, 8, 0], 4, [-3, 0, 4]),
    row("end +y", [0, 1, 0], [2, 0, 0], [6, 0, 0], 7, [0, -1, 0]),
    row("end -y", [0, -1, 0], [2, 0, 0], [0, 0, 6], 7, [0, 1, 0]),
];

const CONE: [Row; 4] = [
    row("side +x", [1, 0, 0], [0, 0, 0], [0, 0, 4], 3, [-2, 1, 0]),
    row("side -x", [-1, 0, 0], [0, 0, 0], [0, 0, 4], 3, [2, 1, 0]),
    row("base", [0, 1, 0], [2, 0, 0], [5, 0, 0], 2, [0, -1, 0]),
    row("above", [0, -1, 0], [2, 0, 0], [5, 0, 0], 2, [-2, 1, 0]),
];

const WEDGE: [Row; 6] = [
    row("slant +x", [1, 0, 0], [0, 0, 0], [0, 0, 6], 6, [-4, 3, 0]),
    row("slant -x", [-1, 0, 0], [0, 0, 0], [0, 0, 6], 6, [4, 3, 0]),
    row("end +z", [0, 0, 1], [0, 0, 0], [7, 0, 0], 5, [0, 0, -1]),
    row("end -z", [0, 0, -1], [0, 0, 0], [7, 0, 0], 5, [0, 0, 1]),
    row("base", [0, 1, 0], [2, 0, 0], [10, 0, 0], 4, [0, -1, 0]),
    row("above", [0, -1, 0], [3, 0, 0], [10, 0, 0], 4, [-4, 3, 0]),
];

/// `(L, m, k)`: large geometry far away, a small body far away, and the same scene close by.
fn scales(at_40: u32, at_56: u32) -> Vec<(i64, i64, u32)> {
    let mut out = Vec::new();
    for far in [1i64 << 61, 1 << 62] {
        out.extend([(far, 1i64 << 40, at_40), (far, 1 << 56, at_56), (far, 1, 0)]);
    }
    out.extend([(1 << 20, 1, 0), (1 << 29, 1 << 20, 0)]);
    out
}

/// Every row at every scale. Four checks of a hit, two of its reach, one beside the shape.
fn run(rows: &[Row], reach: i64, at_40: u32, at_56: u32, shape: impl Fn(Fix128) -> Shape) {
    let mut tally = Tally::default();
    let mut scaled = 0;
    for (far, m, k) in scales(at_40, at_56) {
        assert_eq!(bits_beyond_29(reach * m), k, "the scale of m = {m}");
        scaled += u32::from(k > 0);
        let near = far + 16 * m < 1 << 30;
        assert_eq!(
            near,
            far < 1 << 30,
            "a scene close by stays below the limit"
        );
        let shape = shape(int(m));
        let bound = pow2(k as i32 - 60);
        for r in rows {
            let tag = format!("{} L = {far}, m = {m}, k = {k}", r.name);
            let beside = r.beside.map(|b| b * m);
            let w = shape_world(&shape, r.dir, far, beside);
            let t = far - r.depth * m;
            tally.hit(&tag, cast(&w, r.dir, t + m), t, bound, r.normal, pow2(-60));
            tally.miss(&format!("{tag}, too short"), cast(&w, r.dir, t - m));
            let w = shape_world(&shape, r.dir, far, r.outside.map(|b| b * m));
            tally.miss(&format!("{tag}, beside"), cast(&w, r.dir, far + m));
        }
    }
    assert_eq!(scaled, 4);
    tally.finish(8 * 4 * u32::try_from(rows.len()).expect("few rows"));
}

/// oracle: radius 5, half-height 7. 3 across the axis the side is √(5² − 3²) = 4 before it; the
/// ends are 7 before the centre.
#[test]
fn a_far_cylinder_is_met_where_its_closed_form_says() {
    run(&CYLINDER, 12, 16, 32, |m| Shape::Cylinder {
        radius: m * int(5),
        half_height: m * int(7),
    });
}

/// oracle: radius 4, half-height 4, so the base is 2 below the centre of mass and the tip 6
/// above. The radius there is 4 · 6/8 = 3; it is 2 at the height 2; the slope is 1 in 2, so the
/// normal is along (2, 1).
#[test]
fn a_far_cone_is_met_where_its_closed_form_says() {
    run(&CONE, 10, 16, 32, |m| Shape::Cone {
        radius: m * int(4),
        half_height: m * int(4),
    });
}

/// oracle: width 18, height 12, depth 10, so the base is 4 below the centre of mass and the top
/// edge 8 above. The half width there is 9 · 8/12 = 6; the height 3 beside the middle is
/// 8 − 3 · 12/9 = 4; the slanted normal is along (12, 9).
#[test]
fn a_far_wedge_is_met_where_its_closed_form_says() {
    run(&WEDGE, 42, 18, 34, |m| Shape::Wedge {
        width: m * int(18),
        height: m * int(12),
        depth: m * int(10),
    });
}

/// One ray along x against a child in its own frame: the ray passes at this height and depth.
struct Aim {
    y: i64,
    z: i64,
    /// how far before the child's origin the ray enters and the normal there, or a miss
    want: Option<(i64, [i64; 3])>,
}

const fn aim(y: i64, z: i64, depth: i64, normal: [i64; 3]) -> Aim {
    Aim {
        y,
        z,
        want: Some((depth, normal)),
    }
}

const fn past(y: i64, z: i64) -> Aim {
    Aim { y, z, want: None }
}

/// Two equal children `apart` to each side along y, the second turned half round about x, so
/// that the pair has its centre of mass at the origin. Rays along x at each child and between.
/// Two balls of radius 1 stand 20 to each side of a child along z: they widen the bounds of the
/// body, which a ray past the child along z would miss without ever asking the child.
fn run_children(add: impl Fn(&mut CompoundShape, Vec3Fix, QuatFix), aims: &[Aim]) {
    let half_turn = QuatFix::new(Fix128::ONE, Fix128::ZERO, Fix128::ZERO, Fix128::ZERO);
    let mut tally = Tally::default();
    let mut scaled = 0;
    for (far, apart, k) in [
        (1i64 << 61, 1i64 << 29, 2u32),
        (1 << 62, 1 << 29, 2),
        (1 << 61, 64, 0),
        (1 << 62, 64, 0),
        (1 << 20, 64, 0),
        (1 << 28, 1 << 29, 0),
    ] {
        if far >= 1 << 30 {
            assert_eq!(bits_beyond_29(apart + 32), k, "the scale of {apart}");
        } else {
            assert!(far + 1 < 1 << 30 && apart + 32 < 1 << 30, "below the limit");
        }
        scaled += u32::from(k > 0);
        let bound = pow2(k as i32 - 60);
        let mut c = CompoundShape::new();
        for (y, turn) in [(apart, QuatFix::IDENTITY), (-apart, half_turn)] {
            let at = Vec3Fix::from_int(0, y, 0);
            add(&mut c, at, turn);
            for z in [-20, 20] {
                c.add_sphere(Sphere::new(Vec3Fix::from_int(0, 6, z), int(1)), at, turn);
            }
        }
        for dir in [1i64, -1] {
            let place = |y: i64, z: i64| {
                let mut w = world();
                let i = w
                    .add_compound_body(&c, pow2(-10), Vec3Fix::from_int(dir * far, y, z))
                    .expect("a body with a finite mass");
                assert_eq!(
                    w.bodies[i].rotation,
                    QuatFix::IDENTITY,
                    "the frame is turned"
                );
                w
            };
            for a in aims {
                for turned in [false, true] {
                    let side = if turned { -1 } else { 1 };
                    let tag = format!(
                        "L = {far}, apart {apart}, dir {dir}, turned {turned}, y = {}, z = {}",
                        a.y, a.z
                    );
                    let w = place(-side * (apart + a.y), -side * a.z);
                    let ray = [dir, 0, 0];
                    match a.want {
                        Some((depth, n)) => {
                            let t = far - depth;
                            let n = [n[0] * dir, n[1] * side, n[2] * side];
                            tally.hit(&tag, cast(&w, ray, t + 1), t, bound, n, pow2(-60));
                            tally.miss(&format!("{tag}, too short"), cast(&w, ray, t - 1));
                        }
                        None => tally.miss(&tag, cast(&w, ray, far + 1)),
                    }
                }
            }
            tally.miss(
                &format!("L = {far}, apart {apart}, dir {dir}, between"),
                cast(&place(0, 0), [dir, 0, 0], far + 1),
            );
        }
    }
    assert_eq!(scaled, 2);
    let hits = aims.iter().filter(|a| a.want.is_some()).count();
    let each = 2 * (3 * hits + aims.len() - hits) + 1;
    tally.finish(6 * 2 * u32::try_from(each).expect("few rays"));
}

/// oracle: centre 6 above the child's origin, radius 5: √(5² − 3²) = 4, √(5² − 4²) = 3.
#[test]
fn far_sphere_children_are_met_where_their_closed_form_says() {
    run_children(
        |c, at, turn| c.add_sphere(Sphere::new(Vec3Fix::from_int(0, 6, 0), int(5)), at, turn),
        &[
            aim(6, 3, 4, [-4, 0, 3]),
            aim(10, 0, 3, [-3, 4, 0]),
            past(12, 0),
            past(6, 6),
        ],
    );
}

/// oracle: axis from 4 to 20 above the child's origin, radius 5: the side as a cylinder of
/// radius 5, each end as a sphere of radius 5.
#[test]
fn far_capsule_children_are_met_where_their_closed_form_says() {
    run_children(
        |c, at, turn| {
            c.add_capsule(
                Capsule::new(
                    Vec3Fix::from_int(0, 4, 0),
                    Vec3Fix::from_int(0, 20, 0),
                    int(5),
                ),
                at,
                turn,
            );
        },
        &[
            aim(8, 3, 4, [-4, 0, 3]),
            aim(23, 0, 4, [-4, 3, 0]),
            aim(1, 0, 4, [-4, -3, 0]),
            past(26, 0),
            past(-2, 0),
            past(8, 6),
        ],
    );
}

/// oracle: a box 6 above the child's origin with half sides 3, 4 and 5.
#[test]
fn far_box_children_are_met_where_their_closed_form_says() {
    run_children(
        |c, at, turn| {
            c.add_box(
                OrientedBox::new(
                    Vec3Fix::from_int(0, 6, 0),
                    Vec3Fix::from_int(3, 4, 5),
                    QuatFix::IDENTITY,
                ),
                at,
                turn,
            );
        },
        &[
            aim(6, 2, 3, [-1, 0, 0]),
            aim(9, 4, 3, [-1, 0, 0]),
            past(11, 0),
            past(1, 0),
            past(6, 6),
        ],
    );
}

/// oracle: the hull of the eight corners of a box with half sides 2, 3 and 4, 5 above the
/// child's origin.
#[test]
fn far_hull_children_are_met_where_their_closed_form_says() {
    run_children(
        |c, at, turn| {
            let mut corners = Vec::new();
            for x in [-2, 2] {
                for y in [2, 8] {
                    for z in [-4, 4] {
                        corners.push(Vec3Fix::from_int(x, y, z));
                    }
                }
            }
            c.add_convex_hull(ConvexHull::new(corners), at, turn);
        },
        &[
            aim(5, 1, 2, [-1, 0, 0]),
            aim(7, 3, 2, [-1, 0, 0]),
            past(9, 0),
            past(1, 0),
            past(5, 5),
        ],
    );
}

/// oracle: the closed forms above, asked through the two other queries. All hits come nearest
/// first: a cylinder 4 before its axis, and a compound sphere of the same distance behind it.
#[test]
fn all_hits_and_any_hit_agree_with_the_closed_form_far_away() {
    let (far, m) = (1i64 << 61, 1i64 << 40);
    let filter = RayFilter::default();
    let ray = Vec3Fix::UNIT_X;
    let mut w = shape_world(
        &Shape::Cylinder {
            radius: int(5 * m),
            half_height: int(7 * m),
        },
        [1, 0, 0],
        far,
        [0, 0, 3 * m],
    );
    let mut c = CompoundShape::new();
    let ball = Sphere::new(Vec3Fix::ZERO, int(5));
    let apart = 1i64 << 29;
    c.add_sphere(ball, Vec3Fix::from_int(0, apart, 0), QuatFix::IDENTITY);
    c.add_sphere(ball, Vec3Fix::from_int(0, -apart, 0), QuatFix::IDENTITY);
    w.add_compound_body(&c, pow2(-10), Vec3Fix::from_int(2 * far - m, -apart, 3))
        .expect("a body with a finite mass");
    let (first, second) = (far - 4 * m, 2 * far - m - 4);
    let all = |max_t: i64| {
        w.cast_ray_all(Vec3Fix::ZERO, ray, int(max_t), &filter)
            .expect("no SDF collider in this world has walls")
    };
    let any = |max_t: i64| {
        w.cast_ray_any(Vec3Fix::ZERO, ray, int(max_t), &filter)
            .expect("no SDF collider in this world has walls")
    };
    let mut tally = Tally::default();
    let both = all(second + 1);
    assert_eq!(both.len(), 2);
    tally.hit(
        "all, first",
        Some(both[0]),
        first,
        pow2(16 - 60),
        [-4, 0, -3],
        pow2(-60),
    );
    let mut behind = both[1];
    assert_eq!(behind.body, Some(1));
    behind.body = Some(0);
    tally.hit(
        "all, second",
        Some(behind),
        second,
        pow2(2 - 60),
        [-4, 0, -3],
        pow2(-60),
    );
    tally.check(all(second - 1).len() == 1, || {
        "all, second out of reach".into()
    });
    tally.check(all(first - m).is_empty(), || {
        "all, both out of reach".into()
    });
    tally.check(any(first + m), || "any, first in reach".into());
    tally.check(!any(first - m), || "any, both out of reach".into());
    // the pair of spheres alone
    let mut w = world();
    w.add_compound_body(&c, pow2(-10), Vec3Fix::from_int(far, apart, -3))
        .expect("a body with a finite mass");
    for (max_t, want) in [(far - 3, true), (far - 5, false)] {
        let got = w
            .cast_ray_any(Vec3Fix::ZERO, ray, int(max_t), &filter)
            .expect("no SDF collider in this world has walls");
        tally.check(got == want, || format!("any, a child, up to {max_t}"));
    }
    tally.finish(10);
}
