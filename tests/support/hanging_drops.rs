//! What the tests of hanging drops share: shapes with an exact distance, the Young-Laplace equation integrated here,
//! and a scene that drives `ParticleSystem::step_with_held_drops`. No expected value comes from the crate.

#![allow(dead_code, reason = "each test file uses a part of it")]
#![allow(
    clippy::disallowed_methods,
    reason = "analytic reference: the closed forms are evaluated in f64 by the test, not by the engine"
)]

use alice_physics_core::hanging_drop::{Carried, HoldRefusal, HoldRule, Holding};
use alice_physics_core::math::{Fix128, Vec3Fix};
use alice_physics_core::particle::{
    HeldEvents, HeldTarget, LandingTarget, Particle, ParticleSystem, RunOff,
};
use alice_physics_core::rng::DeterministicRng;
use alice_physics_core::sdf_collider::ClosureSdf;
use std::f64::consts::PI;
use std::sync::Arc;

pub type V = [f64; 3];

pub const G: f64 = 9.81;
/// water at 20 C: N/m and kg/m^3
pub const GAMMA: f64 = 0.0728;
pub const RHO: f64 = 998.0;
/// the reach of the fields (m)
pub const TRAVEL: f64 = 0.01;

/// the capillary length of a liquid (m)
pub fn capillary(gamma: f64, rho: f64) -> f64 {
    (gamma / (rho * G)).sqrt()
}

pub fn fix(p: V) -> Vec3Fix {
    Vec3Fix::new(
        Fix128::from_f64(p[0]),
        Fix128::from_f64(p[1]),
        Fix128::from_f64(p[2]),
    )
}

pub fn f64s(p: Vec3Fix) -> V {
    [p.x.to_f64(), p.y.to_f64(), p.z.to_f64()]
}

/// the bits of a mass as one integer
pub fn raw(m: Fix128) -> i128 {
    (i128::from(m.hi) << 64) | i128::from(m.lo)
}

pub fn from_raw(bits: i128) -> Fix128 {
    Fix128::from_raw((bits >> 64) as i64, bits as u64)
}

pub fn add(a: V, b: V, s: f64) -> V {
    [a[0] + s * b[0], a[1] + s * b[1], a[2] + s * b[2]]
}

pub fn dot(a: V, b: V) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

pub fn norm(a: V) -> f64 {
    dot(a, a).sqrt()
}

pub fn apart(a: V, b: V) -> f64 {
    norm(add(a, b, -1.0))
}

/// a rotation about a unit axis, as rows
pub type M = [V; 3];

pub fn turn(axis: V, angle: f64) -> M {
    let n = norm(axis);
    let [x, y, z] = [axis[0] / n, axis[1] / n, axis[2] / n];
    let (s, c) = angle.sin_cos();
    let k = 1.0 - c;
    [
        [c + x * x * k, x * y * k - z * s, x * z * k + y * s],
        [y * x * k + z * s, c + y * y * k, y * z * k - x * s],
        [z * x * k - y * s, z * y * k + x * s, c + z * z * k],
    ]
}

pub fn mul(m: &M, v: V) -> V {
    [dot(m[0], v), dot(m[1], v), dot(m[2], v)]
}

pub fn transpose(m: &M) -> M {
    [
        [m[0][0], m[1][0], m[2][0]],
        [m[0][1], m[1][1], m[2][1]],
        [m[0][2], m[1][2], m[2][2]],
    ]
}

/// A solid given by the nearest point of its surface: signed distance and outward normal, exact.
#[derive(Clone)]
pub struct Shape(Arc<dyn Fn(V) -> (f64, V) + Send + Sync>);

impl Shape {
    pub fn new(near: impl Fn(V) -> (f64, V) + Send + Sync + 'static) -> Self {
        Self(Arc::new(near))
    }

    pub fn distance(&self, p: V) -> f64 {
        (self.0)(p).0
    }

    pub fn field(&self) -> ClosureSdf {
        let (a, b) = (self.0.clone(), self.0.clone());
        let at = |x: f32, y: f32, z: f32| [f64::from(x), f64::from(y), f64::from(z)];
        ClosureSdf::new(
            move |x, y, z| a(at(x, y, z)).0 as f32,
            move |x, y, z| {
                let n = b(at(x, y, z)).1;
                (n[0] as f32, n[1] as f32, n[2] as f32)
            },
        )
    }

    /// the same distance with the normal read from it by differences over `h` to either side
    pub fn field_by_differences(&self, h: f64) -> ClosureSdf {
        let (a, b) = (self.clone(), self.clone());
        let at = |x: f32, y: f32, z: f32| [f64::from(x), f64::from(y), f64::from(z)];
        ClosureSdf::new(
            move |x, y, z| a.distance(at(x, y, z)) as f32,
            move |x, y, z| {
                let p = at(x, y, z);
                let g = [0, 1, 2].map(|k| {
                    let mut e = [0.0; 3];
                    e[k] = 1.0;
                    b.distance(add(p, e, h)) - b.distance(add(p, e, -h))
                });
                let n = g.map(|x| x / norm(g));
                (n[0] as f32, n[1] as f32, n[2] as f32)
            },
        )
    }

    /// the shape turned by `m` and moved by `c`
    pub fn placed(&self, m: M, c: V) -> Self {
        let (near, back) = (self.0.clone(), transpose(&m));
        Self::new(move |p| {
            let (d, n) = near(mul(&back, add(p, c, -1.0)));
            (d, mul(&m, n))
        })
    }

    pub fn union(shapes: Vec<Self>) -> Self {
        Self::new(move |p| {
            shapes
                .iter()
                .map(|s| (s.0)(p))
                .min_by(|a, b| a.0.total_cmp(&b.0))
                .expect("a union of at least one")
        })
    }

    /// a box about the origin; on an edge or corner the normal is that of the axis `pick` counts to
    pub fn block(half: V, pick: usize) -> Self {
        Self::new(move |p| {
            let c = [0, 1, 2].map(|k| p[k].clamp(-half[k], half[k]));
            let out = add(p, c, -1.0);
            let d = norm(out);
            if d > 1e-9 {
                return (d, out.map(|x| x / d));
            }
            let deep = [0, 1, 2].map(|k| half[k] - p[k].abs());
            let least = deep[0].min(deep[1]).min(deep[2]);
            let faces: Vec<usize> = (0..3).filter(|&k| deep[k] < least + 1e-7).collect();
            let k = faces[pick % faces.len()];
            let mut n = [0.0; 3];
            n[k] = 1.0_f64.copysign(p[k]);
            (-least, n)
        })
    }

    /// a convex polygon in x and y, counter-clockwise, without end in z
    pub fn prism(corners: Vec<[f64; 2]>, pick: usize) -> Self {
        Self::new(move |p| {
            let count = corners.len();
            let mut inside = Vec::with_capacity(count);
            let mut best = (f64::MAX, [0.0; 3]);
            for i in 0..count {
                let (a, b) = (corners[i], corners[(i + 1) % count]);
                let e = [b[0] - a[0], b[1] - a[1]];
                let length = e[0].hypot(e[1]);
                let n = [e[1] / length, -e[0] / length];
                let w = [p[0] - a[0], p[1] - a[1]];
                inside.push((w[0] * n[0] + w[1] * n[1], n));
                let t = ((w[0] * e[0] + w[1] * e[1]) / (length * length)).clamp(0.0, 1.0);
                let o = [w[0] - t * e[0], w[1] - t * e[1]];
                let d = o[0].hypot(o[1]);
                if d < best.0 {
                    best = (d, [o[0], o[1], 0.0]);
                }
            }
            let deepest = inside.iter().map(|s| s.0).fold(f64::MIN, f64::max);
            if deepest > 0.0 && best.0 > 1e-9 {
                return (best.0, best.1.map(|x| x / best.0));
            }
            let faces: Vec<[f64; 2]> = inside
                .iter()
                .filter(|s| s.0 > deepest - 1e-7)
                .map(|s| s.1)
                .collect();
            let n = faces[pick % faces.len()];
            (deepest, [n[0], n[1], 0.0])
        })
    }

    /// everything above y = 0
    pub fn ceiling() -> Self {
        Self::new(|p| (-p[1], [0.0, -1.0, 0.0]))
    }

    /// a level round bar along z whose lowest line is at y = 0
    pub fn bar(r: f64) -> Self {
        Self::new(move |p| {
            let o = [p[0], p[1] - r];
            let d = o[0].hypot(o[1]);
            (d - r, [o[0] / d, o[1] / d, 0.0])
        })
    }

    /// a ball whose lowest point is the origin
    pub fn ball(r: f64) -> Self {
        Self::new(move |p| {
            let o = [p[0], p[1] - r, p[2]];
            let d = norm(o);
            (d - r, o.map(|x| x / d))
        })
    }

    /// the solid outside a round tunnel along z whose highest line is at y = 0
    pub fn hollow(r: f64) -> Self {
        Self::new(move |p| {
            let o = [p[0], p[1] + r];
            let d = o[0].hypot(o[1]);
            (r - d, [-o[0] / d, -o[1] / d, 0.0])
        })
    }

    /// an ellipsoid with these half axes whose lowest point is the origin
    pub fn ellipsoid(half: V) -> Self {
        Self::new(move |p| {
            let q = [p[0], p[1] - half[1], p[2]];
            let g = |t: f64| {
                (0..3)
                    .map(|k| (half[k] * q[k] / (t + half[k] * half[k])).powi(2))
                    .sum::<f64>()
                    - 1.0
            };
            let least = half[0].min(half[1]).min(half[2]);
            let (mut lo, mut hi) = (-least * least * (1.0 - 1e-12), 1.0);
            for _ in 0..90 {
                let m = f64::midpoint(lo, hi);
                if g(m) > 0.0 {
                    lo = m;
                } else {
                    hi = m;
                }
            }
            let t = f64::midpoint(lo, hi);
            let on = [0, 1, 2].map(|k| half[k] * half[k] * q[k] / (t + half[k] * half[k]));
            let n = [0, 1, 2].map(|k| on[k] / (half[k] * half[k]));
            let n = n.map(|x| x / norm(n));
            (dot(add(q, on, -1.0), n), n)
        })
    }
}

/// a pendant drop's profile from its lowest point, lengths in capillary lengths, `2 k` the curvature sum there:
/// x' = cos p, z' = sin p, p' = 2 k - z - sin p / x, v' = pi x^2 sin p
fn slope(y: [f64; 4], k: f64) -> [f64; 4] {
    let [x, z, p, _] = y;
    let round = if x > 1e-9 { p.sin() / x } else { k };
    [p.cos(), p.sin(), 2.0 * k - z - round, PI * x * x * p.sin()]
}

/// the largest volume over all profiles at the first `places` places where `g` changes its sign. On a tip the largest is
/// where two of those places meet, and near it the volume goes with the root of the distance in `k`: the search narrows down
fn largest(places: usize, g: impl Fn([f64; 4]) -> f64) -> f64 {
    let at = |k: f64, step: f64| {
        let h = step.min(0.03 / k);
        let (mut y, mut best, mut seen) = ([0.0; 4], 0.0_f64, 0);
        for n in 0..(9.0 / h) as usize {
            let go = |a: [f64; 4], b: [f64; 4], s: f64| [0, 1, 2, 3].map(|i| a[i] + s * b[i]);
            let a = slope(y, k);
            let b = slope(go(y, a, h / 2.0), k);
            let c = slope(go(y, b, h / 2.0), k);
            let d = slope(go(y, c, h), k);
            let next =
                [0, 1, 2, 3].map(|i| y[i] + h / 6.0 * (a[i] + 2.0 * b[i] + 2.0 * c[i] + d[i]));
            let (u, w) = (g(y), g(next));
            if n > 2 && u * w < 0.0 {
                best = best.max(y[3] + u / (u - w) * (next[3] - y[3]));
                seen += 1;
            }
            y = next;
            if seen == places || y[0] < 1e-4 || y[2] < -0.3 || y[2] > PI + 0.3 {
                break;
            }
        }
        best
    };
    let (mut near, mut width, mut best) = (1.602, 1.6, 0.0);
    for (parts, step) in [
        (400, 0.02),
        (20, 0.004),
        (20, 0.002),
        (20, 0.001),
        (20, 0.0005),
    ] {
        let from = near;
        best = 0.0;
        for i in -parts..=parts {
            let k = from + width * f64::from(i) / f64::from(parts);
            let v = if k > 0.0 { at(k, step) } else { 0.0 };
            if v > best {
                (best, near) = (v, k);
            }
        }
        width *= 3.0 / f64::from(parts);
    }
    best
}

/// the largest drop under a level plate at this contact angle (degrees), in capillary lengths cubed
pub fn plate_limit(angle: f64) -> f64 {
    let t = angle.to_radians();
    largest(2, move |y| y[2] - t)
}

/// the largest drop on a level tip of radius `r` capillary lengths, in capillary lengths cubed; on a thin tip its neck is
/// narrower than the tip, so the third place where the profile has the tip's radius counts too
pub fn tip_limit(r: f64) -> f64 {
    largest(3, move |y| y[0] - r)
}

/// the law of the cylinder paper, eq. (6), `r` in capillary lengths
pub fn round_factor(angle: f64, r: f64) -> f64 {
    let x = if (r - 1.0).abs() < 1e-9 {
        1.0
    } else {
        r.ln() / (r - 1.0)
    };
    (-(0.32 * angle.to_radians().cos() + 0.64) * x).exp()
}

/// the foot of the largest drop under a plate at 30, 60 and 90 degrees (capillary lengths), from the design's table
pub const FOOT: [(f64, f64); 3] = [(30.0, 2.301), (60.0, 1.500), (90.0, 0.842)];

pub fn rule(angle: f64, reach: f64) -> HoldRule {
    rule_of(GAMMA, RHO, angle, 0.1, reach, 4096).expect("a rule in range")
}

pub fn rule_of(
    gamma: f64,
    rho: f64,
    angle: f64,
    held_slope: f64,
    reach: f64,
    max_held: usize,
) -> Result<HoldRule, HoldRefusal> {
    let x = Fix128::from_f64;
    HoldRule::new(
        x(gamma),
        x(rho),
        x(angle.to_radians().cos()),
        x(held_slope),
        x(reach),
        max_held,
    )
}

pub fn from_field() -> HeldTarget<'static> {
    HeldTarget {
        holding: Holding::Field,
        motion: None,
    }
}

pub fn tip(r: f64) -> HeldTarget<'static> {
    HeldTarget {
        holding: Holding::Tip(Fix128::from_f64(r)),
        motion: None,
    }
}

/// a system without emitters, driven one step at a time
pub struct Scene {
    pub sys: ParticleSystem,
    pub rng: DeterministicRng,
    pub rule: HoldRule,
    pub dt: Fix128,
    pub drag: f64,
    pub travel: f64,
}

impl Scene {
    pub fn new(rule: HoldRule) -> Self {
        let mut sys = ParticleSystem::new(1 << 16, fix([0.0, -G, 0.0]));
        sys.damping = Fix128::ONE;
        Self {
            sys,
            rng: DeterministicRng::new(1),
            rule,
            dt: Fix128::from_ratio(1, 60),
            drag: 30.0,
            travel: TRAVEL,
        }
    }

    pub fn put(&mut self, mass: Fix128, at: V, velocity: V) -> usize {
        self.sys.particles.push(Particle::new(
            fix(at),
            fix(velocity),
            Fix128::from_int(100_000),
            mass,
        ));
        self.sys.particles.len() - 1
    }

    /// a parcel that lands at `at` in the next step, on a face of this outward normal: from 0.03 mm outside to 0.12 mm
    /// inside, short enough for the thinnest solid used here, with the velocity `along` the face beside it
    pub fn touch(&mut self, mass: Fix128, at: V, normal: V, along: V) -> usize {
        let dt = self.dt.to_f64();
        let v = add([0.0, G * dt, 0.0], normal, -1.5e-4 / dt);
        self.put(mass, add(at, normal, 3e-5), add(v, along, 1.0))
    }

    /// a parcel that lands on an underside at `at` in the next step
    pub fn feed(&mut self, mass: Fix128, at: V) -> usize {
        self.touch(mass, at, [0.0, -1.0, 0.0], [0.0; 3])
    }

    pub fn try_step(
        &mut self,
        field: &ClosureSdf,
        held: HeldTarget<'_>,
    ) -> Result<HeldEvents, HoldRefusal> {
        self.sys.step_with_held_drops(
            self.dt,
            &mut self.rng,
            &[LandingTarget::Field(field)],
            &[held],
            Fix128::from_f64(self.travel),
            RunOff {
                drag: Fix128::from_f64(self.drag),
                drip_cos: Fix128::from_ratio(1, 2),
            },
            &self.rule,
        )
    }

    pub fn step(&mut self, field: &ClosureSdf, held: HeldTarget<'_>) -> HeldEvents {
        self.try_step(field, held).expect("the step is not refused")
    }

    /// feeds one parcel and steps until it hangs or has joined; returns the falls on the way
    pub fn hang(
        &mut self,
        field: &ClosureSdf,
        held: HeldTarget<'_>,
        mass: Fix128,
        at: V,
    ) -> Vec<alice_physics_core::particle::HeldFall> {
        let i = self.feed(mass, at);
        let mut falls = Vec::new();
        for _ in 0..4 {
            let e = self.step(field, held);
            for f in &e.fallen {
                let age = self.sys.particles[f.particle].age;
                assert_eq!(age, Fix128::ZERO, "a drop's life begins with its fall");
            }
            falls.extend(e.fallen);
            if e.held.contains(&i) || e.joined.iter().any(|j| j.from == i) {
                return falls;
            }
        }
        panic!("parcel {i} neither hangs nor joined within 4 steps");
    }

    /// the index of the one drop that hangs
    pub fn only(&self) -> usize {
        let all = self.hanging();
        assert_eq!(all.len(), 1, "one drop hangs, not {}", all.len());
        all[0]
    }

    pub fn hanging(&self) -> Vec<usize> {
        (0..self.sys.particles.len())
            .filter(|&i| self.sys.held_drop(i).is_some())
            .collect()
    }

    /// the sum of all living particles, bit for bit
    pub fn mass(&self) -> i128 {
        let alive = self.sys.particles.iter().filter(|p| p.alive);
        alive.map(|p| raw(p.mass)).sum()
    }
}

/// how close two readings of one place may lie: the landing tolerance and 8 f32 ulps at 0.1 m, each once per reading
pub const PLACE: f64 = 2.0 * (TRAVEL / 16_777_216.0 + 8.0 * 7.45e-9);

/// the same for coordinates up to `extent` (m), after `steps` steps
pub fn drift(extent: f64, steps: u32) -> f64 {
    f64::from(steps) * 2.0 * (TRAVEL + 8.0 * extent) / 16_777_216.0
}

/// the motion that takes a solid from one placing to the next
pub fn between(m0: M, c0: V, m1: M, c1: V) -> impl Fn(V) -> Option<V> {
    move |p| {
        let body = mul(&transpose(&m0), add(p, c0, -1.0));
        Some(add(mul(&m1, body), c1, 1.0))
    }
}

pub fn moved(to: &impl Fn(V) -> Option<V>) -> impl Fn(Vec3Fix) -> Carried + '_ {
    move |p| to(f64s(p)).map_or(Carried::Gone, |q| Carried::To(fix(q)))
}
