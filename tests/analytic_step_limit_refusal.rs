//! The marches of `sdf_ccd` read a walled field's `step_limit` at every step
//! and refuse an answer that cannot bound a step.
//!
//! Derivation (oracle): a march advances by `min(gap · safety, limit · scale)`.
//! An answer `limit ≤ 0` (`0`, `−0`, negative, `−∞`) advances by nothing or
//! backwards, and `NaN` makes the step undefined, so the march cannot use it:
//! it is refused as `WalledFieldRefusal::StepLimit { limit }`, the answer as
//! given, before any time of impact is returned. `+∞` is the contract's answer
//! for "no wall ahead" (`SdfField::step_limit`): `min(step, +∞) = step`, so the
//! march is the march of the same field without walls (which never reads the
//! limit), bit for bit. The refusal is the same in a release build (no
//! `debug_assert` stands in for it).
//!
//! The field: `d = 5 − |x|` (the slab `|x| < 5` seen from inside, surfaces at
//! `x = ±5`, Lipschitz 1), clearance `1/2`. Its limit is `+∞` for a direction
//! with `dx ≥ 0` and the switched answer for `dx < 0`, so a march along `−x`
//! reads the answer and a march along `+x` never reads anything but `+∞`.
//!
//! Author: Moroya Sakamoto

use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::Arc;

use alice_physics_core::ccd::TOI;
use alice_physics_core::math::{Fix128, QuatFix, Vec3Fix};
use alice_physics_core::sdf_ccd::{ray_march_sdf, sphere_trace_sdf_field, SdfCcdConfig};
use alice_physics_core::sdf_collider::{SdfCollider, SdfField, SdfFrame, WalledFieldRefusal};
use alice_physics_core::sensors::{GaussianNoise, Lidar};
use alice_physics_core::shape_raycast::{RayFilter, RayTarget};
use alice_physics_core::solver::{PhysicsConfig, PhysicsWorld};
use alice_physics_core::world_shape_query::WalledQueryRefusal;

struct Slab {
    /// The answer for `dx < 0`, as `f32` bits.
    answer: Arc<AtomicU32>,
    walled: bool,
}

impl SdfField for Slab {
    fn distance(&self, x: f32, _y: f32, _z: f32) -> f32 {
        5.0 - x.abs()
    }
    fn normal(&self, x: f32, _y: f32, _z: f32) -> (f32, f32, f32) {
        (if x < 0.0 { 1.0 } else { -1.0 }, 0.0, 0.0)
    }
    fn step_limit(&self, _x: f32, _y: f32, _z: f32, dx: f32, _dy: f32, _dz: f32) -> f32 {
        if dx < 0.0 {
            f32::from_bits(self.answer.load(Ordering::SeqCst))
        } else {
            f32::INFINITY
        }
    }
    fn wall_clearance(&self) -> f32 {
        if self.walled {
            0.5
        } else {
            f32::INFINITY
        }
    }
}

/// A walled slab answering `+∞` until the returned handle sets another answer.
fn slab() -> (Slab, Arc<AtomicU32>) {
    let answer = Arc::new(AtomicU32::new(f32::INFINITY.to_bits()));
    (
        Slab {
            answer: Arc::clone(&answer),
            walled: true,
        },
        answer,
    )
}

fn unwalled() -> Slab {
    Slab {
        answer: Arc::new(AtomicU32::new(f32::INFINITY.to_bits())),
        walled: false,
    }
}

/// The answers that cannot bound a step.
const BAD: [f32; 6] = [
    0.0,
    -0.0,
    -1.0,
    f32::NEG_INFINITY,
    f32::NAN,
    -f32::MIN_POSITIVE,
];

/// `Err(StepLimit { limit })` with `limit` bit for bit `want` (NaN included).
#[track_caller]
fn assert_step_limit<T: core::fmt::Debug>(got: Result<T, WalledFieldRefusal>, want: f32) {
    match got {
        Err(WalledFieldRefusal::StepLimit { limit }) => {
            assert_eq!(limit.to_bits(), want.to_bits(), "the answer as given");
        }
        other => panic!("want StepLimit {{ limit: {want} }}, got {other:?}"),
    }
}

fn v(x: f64, y: f64, z: f64) -> Vec3Fix {
    Vec3Fix::new(
        Fix128::from_f64(x),
        Fix128::from_f64(y),
        Fix128::from_f64(z),
    )
}

fn trace(field: &Slab, dx: f64) -> Result<Option<TOI>, WalledFieldRefusal> {
    sphere_trace_sdf_field(
        v(0.0, 0.0, 0.0),
        v(dx, 0.0, 0.0),
        Fix128::from_ratio(1, 4),
        field,
        &SdfFrame::IDENTITY,
        &SdfCcdConfig::default(),
    )
}

fn march(c: &SdfCollider, dx: f64) -> Result<Option<TOI>, WalledFieldRefusal> {
    ray_march_sdf(
        v(0.0, 0.0, 0.0),
        v(dx, 0.0, 0.0),
        Fix128::from_int(10),
        c,
        &SdfCcdConfig::default(),
    )
}

fn collider(field: Slab) -> SdfCollider {
    SdfCollider::new_static(Box::new(field), Vec3Fix::ZERO, QuatFix::IDENTITY)
        .expect("clearance 1/2 is positive")
}

#[test]
fn a_sphere_trace_refuses_a_step_limit_that_cannot_bound_a_step() {
    let (field, answer) = slab();
    assert!(
        trace(&field, -8.0).expect("+inf").is_some(),
        "the trace reaches x = -5"
    );
    for bad in BAD {
        answer.store(bad.to_bits(), Ordering::SeqCst);
        assert_step_limit(trace(&field, -8.0), bad);
        // a march along +x reads only +inf: unaffected
        assert!(trace(&field, 8.0).expect("+x reads +inf").is_some());
    }
}

#[test]
fn a_ray_march_refuses_a_step_limit_that_cannot_bound_a_step() {
    let (field, answer) = slab();
    let c = collider(field);
    assert!(
        march(&c, -1.0).expect("+inf").is_some(),
        "the ray reaches x = -5"
    );
    for bad in BAD {
        answer.store(bad.to_bits(), Ordering::SeqCst);
        assert_step_limit(march(&c, -1.0), bad);
        assert!(march(&c, 1.0).expect("+x reads +inf").is_some());
    }
}

#[test]
fn an_infinite_step_limit_marches_as_the_field_without_walls() {
    let (field, _answer) = slab();
    let plain = unwalled();
    for dx in [-8.0, 8.0] {
        let walled = trace(&field, dx).expect("+inf is an answer");
        assert!(walled.is_some());
        assert_eq!(
            walled,
            trace(&plain, dx).expect("no walls"),
            "trace dx {dx}"
        );
    }
    let (field, _answer) = slab();
    let (walled, plain) = (collider(field), collider(unwalled()));
    for dx in [-1.0, 1.0] {
        let got = march(&walled, dx).expect("+inf is an answer");
        assert!(got.is_some());
        assert_eq!(got, march(&plain, dx).expect("no walls"), "march dx {dx}");
    }
}

fn world_with_slab() -> (PhysicsWorld, Arc<AtomicU32>) {
    let (field, answer) = slab();
    let mut w = PhysicsWorld::new(PhysicsConfig::default());
    w.add_sdf_collider(collider(field))
        .expect("no body to refuse it");
    (w, answer)
}

#[test]
fn the_world_ray_queries_refuse_a_step_limit_named_by_collider() {
    let (w, answer) = world_with_slab();
    let f = RayFilter::default();
    let (o, d, max) = (v(0.0, 0.0, 0.0), v(-1.0, 0.0, 0.0), Fix128::from_int(10));
    let hit = w.cast_ray(o, d, max, &f).expect("+inf").expect("the slab");
    assert_eq!(hit.target, RayTarget::Sdf(0));
    for bad in [0.0f32, -1.0] {
        answer.store(bad.to_bits(), Ordering::SeqCst);
        let want: Result<(), _> = Err(WalledQueryRefusal {
            collider: 0,
            refusal: WalledFieldRefusal::StepLimit { limit: bad },
        });
        assert_eq!(w.cast_ray(o, d, max, &f).map(|_| ()), want);
        assert_eq!(w.cast_ray_all(o, d, max, &f).map(|_| ()), want);
        assert_eq!(w.cast_ray_any(o, d, max, &f).map(|_| ()), want);
        let sphere = w.cast_sphere(o, Fix128::ZERO, d, max, &f);
        assert_eq!(sphere.map(|_| ()), want);
    }
}

/// Two rays, `+x` first (reads only `+∞`), then `−x` (reads the answer): a
/// refused scan draws no noise, so the next scan of the same sensor equals a
/// fresh sensor's first scan.
#[test]
fn a_refused_lidar_scan_draws_no_noise() {
    let (w, answer) = world_with_slab();
    let pi = Fix128::PI;
    let sensor = || {
        Lidar::new(
            (Fix128::ZERO, pi, 2),
            (Fix128::ZERO, Fix128::ZERO, 1),
            Fix128::from_int(10),
        )
        .with_noise(GaussianNoise::new(Fix128::from_ratio(1, 100), 7))
    };
    let mut refused = sensor();
    answer.store(0.0f32.to_bits(), Ordering::SeqCst);
    let got = refused.scan(&w).map(|_| ());
    assert_eq!(
        got,
        Err(WalledQueryRefusal {
            collider: 0,
            refusal: WalledFieldRefusal::StepLimit { limit: 0.0 },
        })
    );
    answer.store(f32::INFINITY.to_bits(), Ordering::SeqCst);
    let after = refused.scan(&w).expect("+inf");
    let fresh = sensor().scan(&w).expect("+inf");
    assert_eq!(
        after.ranges.iter().flatten().count(),
        2,
        "both rays hit the slab"
    );
    assert_eq!(after, fresh, "the refused scan drew no noise");
}
