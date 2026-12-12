//! The intersection-contour energy of one carried self-intersection key and its gradient
//! for a relative translation of the two sides.
//!
//! # MODEL
//!
//! **Equations.** A key's intersection segment has two endpoints, each where an edge pierces the plane of a
//! triangle: `p = x0 + s (x1 − x0)`, `s = N / D`, `N = n · (q − x0)`, `D = n · (x1 − x0)`,
//! with `n = (q1 − q) × (q2 − q)` the unnormalised normal of the pierced triangle `(q, q1, q2)`
//! (`s` does not depend on the scale of `n`). The energy is the squared segment length
//! `E = ‖p1 − p0‖²`. One side moves by a translation `t`:
//!
//! - the pierced triangle moves (its plane shifts, `N` changes by `n · t`):
//!   `dp/dt = (x1 − x0) nᵀ / D`;
//! - the piercing edge moves across a still plane: `dp/dt = I − (x1 − x0) nᵀ / D`;
//! - a shared vertex of a fold stays: `dp/dt = 0`.
//!
//! `g = ∂E/∂t = 2 (J1ᵀ r − J0ᵀ r)`, `r = p1 − p0`. Each `Jᵀ r` is evaluated as
//! `n ((x1 − x0) · r) / D` (and `r` minus that for a moving edge), so each endpoint costs one
//! division. An endpoint with `D = 0` (edge parallel to the pierced plane) has no gradient:
//! the function returns `None`.
//!
//! **Units.** Positions and `p` in m, `E` in m², `g` in m (`∂E/∂t` with `t` in m); `s` is
//! non-dimensional.
//!
//! **Conservation.** None to state: this evaluates a quantity and its gradient and moves
//! nothing (the repair step that uses `g` states its own momentum rule).
//!
//! **Valid range.** Any pose with `D ≠ 0` at both endpoints; `D = 0` returns `None` (no
//! division). Values must keep the products inside `Fix128`.
//!
//! **Approximations.** Squared length instead of length (same zero set, no square root); the
//! gradient is for a rigid translation of one side only (no rotation); `n` and `D` are held
//! fixed, which is exact under a translation. Rounding: one `Fix128` rounding per product and
//! quotient, bounded per scene by the oracle below.
//!
//! **Validation.** `the_gradient_matches_the_exact_central_difference_on_an_x_key`,
//! `the_gradient_matches_the_exact_central_difference_on_a_fold_key` (exact rational central
//! difference and a propagated rounding bound) and
//! `an_edge_parallel_to_the_pierced_plane_has_no_gradient`.
//!
//! **Tiers.** L0 only: no lighter tier.

use crate::math::{Fix128, Vec3Fix};

/// Which side of an endpoint moves under the translation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Mover {
    /// The pierced triangle moves; the edge stays.
    Plane,
    /// The piercing edge moves; the triangle stays.
    Edge,
}

/// One endpoint of a key's intersection segment.
#[derive(Clone, Copy, Debug)]
pub(crate) enum Endpoint {
    /// Edge `(x0, x1)` pierces triangle `tri`.
    Pierce {
        edge: [Vec3Fix; 2],
        tri: [Vec3Fix; 3],
        mover: Mover,
    },
    /// A vertex shared by the two triangles (a fold): it does not move.
    Fixed(Vec3Fix),
}

/// An endpoint's position and `Jᵀ r` (the transpose of its Jacobian applied to `r`), or
/// `None` when the edge is parallel to the pierced plane.
struct Evaluated {
    p: Vec3Fix,
    /// `(x1 − x0)`, `n` and `D`, kept to apply `Jᵀ` once `r` is known (`None` for `Fixed`).
    lin: Option<(Vec3Fix, Vec3Fix, Fix128, Mover)>,
}

fn evaluate(e: &Endpoint) -> Option<Evaluated> {
    match *e {
        Endpoint::Fixed(p) => Some(Evaluated { p, lin: None }),
        Endpoint::Pierce { edge, tri, mover } => {
            let [x0, x1] = edge;
            let [q, q1, q2] = tri;
            let n = (q1 - q).cross(q2 - q);
            let d_edge = x1 - x0;
            let den = n.dot(d_edge);
            if den == Fix128::ZERO {
                return None;
            }
            let num = n.dot(q - x0);
            let s = num / den;
            let p = x0 + d_edge * s;
            Some(Evaluated {
                p,
                lin: Some((d_edge, n, den, mover)),
            })
        }
    }
}

/// `Jᵀ r` for one evaluated endpoint.
fn jt_r(ev: &Evaluated, r: Vec3Fix) -> Vec3Fix {
    match ev.lin {
        None => Vec3Fix::ZERO,
        Some((d_edge, n, den, mover)) => {
            let k = d_edge.dot(r) / den;
            let plane_part = n * k;
            match mover {
                Mover::Plane => plane_part,
                Mover::Edge => r - plane_part,
            }
        }
    }
}

/// `E = ‖p1 − p0‖²` and `g = ∂E/∂t`, or `None` when an endpoint's edge is parallel to the
/// plane it pierces.
// ALLOW-UNWIRED: wiring debt cloth-contour-repair (the contour gradient lands with its oracle before the carried-key repair calls it), oracle src/cloth_contour.rs contour_gradient_tests
pub(crate) fn contour_energy_gradient(ends: &[Endpoint; 2]) -> Option<(Fix128, Vec3Fix)> {
    let e0 = evaluate(&ends[0])?;
    let e1 = evaluate(&ends[1])?;
    let r = e1.p - e0.p;
    let energy = r.dot(r);
    let two = Fix128::from_int(2);
    let g = (jt_r(&e1, r) - jt_r(&e0, r)) * two;
    Some((energy, g))
}

#[cfg(test)]
mod contour_gradient_tests {
    //! Oracle 8 (design item 35 rev 15/16): the gradient against an exact rational evaluation.
    //!
    //! Under a translation `t` of one side, with `n` and `D` fixed, every endpoint is affine in
    //! `t`, so `E(t)` is exactly quadratic and a central difference of `E` in exact rationals is
    //! the exact gradient. The test checks that (step one raw unit, 2^-64), then bounds src's
    //! `Fix128` gradient against it by propagating `(value, err)` through src's own op sequence:
    //! add/sub `err_a + err_b + 2^-64`, mul `|a| err_b + |b| err_a + err_a err_b + 2^-64`, div
    //! `(err_a + |a/b| err_b) / (|b| − err_b) + 2^-64` (fails if `|b| ≤ err_b`). The tracked
    //! evaluation below mirrors `evaluate`, `jt_r` and `contour_energy_gradient` line for line
    //! (same products, same order: `Vec3Fix::dot` is `x x' + y y' + z z'`, `cross` its usual
    //! component order, `v * s` scales each component), and its values must equal src's bits.
    use super::*;
    use num_bigint::BigInt;
    use num_traits::{One, Signed, Zero};

    /// An exact rational `n / d`, `d > 0` (not reduced: the scenes are small).
    #[derive(Clone, Debug)]
    struct R {
        n: BigInt,
        d: BigInt,
    }

    impl R {
        fn int(v: i64) -> R {
            R {
                n: BigInt::from(v),
                d: BigInt::one(),
            }
        }
        fn fix(f: Fix128) -> R {
            let raw = (i128::from(f.hi) << 64) | i128::from(f.lo);
            R {
                n: BigInt::from(raw),
                d: BigInt::one() << 64,
            }
        }
        fn ulp() -> R {
            R {
                n: BigInt::one(),
                d: BigInt::one() << 64,
            }
        }
        fn add(&self, o: &R) -> R {
            R {
                n: &self.n * &o.d + &o.n * &self.d,
                d: &self.d * &o.d,
            }
        }
        fn sub(&self, o: &R) -> R {
            R {
                n: &self.n * &o.d - &o.n * &self.d,
                d: &self.d * &o.d,
            }
        }
        fn mul(&self, o: &R) -> R {
            R {
                n: &self.n * &o.n,
                d: &self.d * &o.d,
            }
        }
        fn div(&self, o: &R) -> R {
            assert!(!o.n.is_zero(), "exact division by zero");
            let (n, d) = (&self.n * &o.d, &self.d * &o.n);
            if d.is_negative() {
                R { n: -n, d: -d }
            } else {
                R { n, d }
            }
        }
        fn abs(&self) -> R {
            R {
                n: self.n.abs(),
                d: self.d.clone(),
            }
        }
        fn le(&self, o: &R) -> bool {
            &self.n * &o.d <= &o.n * &self.d
        }
        fn eq(&self, o: &R) -> bool {
            &self.n * &o.d == &o.n * &self.d
        }
        fn to_f64(&self) -> f64 {
            // display only
            let s = 1u128 << 100;
            let q: BigInt = (&self.n * BigInt::from(s)) / &self.d;
            let qf: f64 = q.to_string().parse().unwrap_or(f64::NAN);
            qf / (s as f64)
        }
    }

    /// src's value and a bound on its distance to the exact value of the same expression.
    #[derive(Clone, Debug)]
    struct T {
        v: Fix128,
        err: R,
    }

    impl T {
        fn exact(v: Fix128) -> T {
            T { v, err: R::int(0) }
        }
        fn add(&self, o: &T) -> T {
            T {
                v: self.v + o.v,
                err: self.err.add(&o.err).add(&R::ulp()),
            }
        }
        fn sub(&self, o: &T) -> T {
            T {
                v: self.v - o.v,
                err: self.err.add(&o.err).add(&R::ulp()),
            }
        }
        fn mul(&self, o: &T) -> T {
            let (a, b) = (R::fix(self.v).abs(), R::fix(o.v).abs());
            let err = a
                .mul(&o.err)
                .add(&b.mul(&self.err))
                .add(&self.err.mul(&o.err))
                .add(&R::ulp());
            T {
                v: self.v * o.v,
                err,
            }
        }
        fn div(&self, o: &T) -> T {
            let (a, b) = (R::fix(self.v), R::fix(o.v).abs());
            assert!(
                !b.le(&o.err),
                "divisor within its own error bound: scene rejected"
            );
            let q = a.div(&R::fix(o.v)).abs();
            let err = self
                .err
                .add(&q.mul(&o.err))
                .div(&b.sub(&o.err))
                .add(&R::ulp());
            T {
                v: self.v / o.v,
                err,
            }
        }
    }

    #[derive(Clone, Debug)]
    struct TV {
        x: T,
        y: T,
        z: T,
    }

    impl TV {
        fn exact(p: Vec3Fix) -> TV {
            TV {
                x: T::exact(p.x),
                y: T::exact(p.y),
                z: T::exact(p.z),
            }
        }
        fn zero() -> TV {
            TV::exact(Vec3Fix::ZERO)
        }
        fn add(&self, o: &TV) -> TV {
            TV {
                x: self.x.add(&o.x),
                y: self.y.add(&o.y),
                z: self.z.add(&o.z),
            }
        }
        fn sub(&self, o: &TV) -> TV {
            TV {
                x: self.x.sub(&o.x),
                y: self.y.sub(&o.y),
                z: self.z.sub(&o.z),
            }
        }
        fn scale(&self, s: &T) -> TV {
            TV {
                x: self.x.mul(s),
                y: self.y.mul(s),
                z: self.z.mul(s),
            }
        }
        fn dot(&self, o: &TV) -> T {
            self.x
                .mul(&o.x)
                .add(&self.y.mul(&o.y))
                .add(&self.z.mul(&o.z))
        }
        fn cross(&self, o: &TV) -> TV {
            TV {
                x: self.y.mul(&o.z).sub(&self.z.mul(&o.y)),
                y: self.z.mul(&o.x).sub(&self.x.mul(&o.z)),
                z: self.x.mul(&o.y).sub(&self.y.mul(&o.x)),
            }
        }
    }

    // mirrors `evaluate` (cloth_contour.rs) line for line
    fn t_evaluate(e: &Endpoint) -> (TV, Option<(TV, TV, T, Mover)>) {
        match *e {
            Endpoint::Fixed(p) => (TV::exact(p), None),
            Endpoint::Pierce { edge, tri, mover } => {
                let (x0, x1) = (TV::exact(edge[0]), TV::exact(edge[1]));
                let (q, q1, q2) = (TV::exact(tri[0]), TV::exact(tri[1]), TV::exact(tri[2]));
                let n = q1.sub(&q).cross(&q2.sub(&q));
                let d_edge = x1.sub(&x0);
                let den = n.dot(&d_edge);
                let num = n.dot(&q.sub(&x0));
                let s = num.div(&den);
                let p = x0.add(&d_edge.scale(&s));
                (p, Some((d_edge, n, den, mover)))
            }
        }
    }

    // mirrors `jt_r`
    fn t_jt_r(lin: &Option<(TV, TV, T, Mover)>, r: &TV) -> TV {
        match lin {
            None => TV::zero(),
            Some((d_edge, n, den, mover)) => {
                let k = d_edge.dot(r).div(den);
                let plane_part = n.scale(&k);
                match mover {
                    Mover::Plane => plane_part,
                    Mover::Edge => r.sub(&plane_part),
                }
            }
        }
    }

    // mirrors `contour_energy_gradient`
    fn t_gradient(ends: &[Endpoint; 2]) -> TV {
        let (p0, l0) = t_evaluate(&ends[0]);
        let (p1, l1) = t_evaluate(&ends[1]);
        let r = p1.sub(&p0);
        let two = T::exact(Fix128::from_int(2));
        t_jt_r(&l1, &r).sub(&t_jt_r(&l0, &r)).scale(&two)
    }

    type RV = [R; 3];

    fn rv(p: Vec3Fix) -> RV {
        [R::fix(p.x), R::fix(p.y), R::fix(p.z)]
    }
    fn rsub(a: &RV, b: &RV) -> RV {
        [a[0].sub(&b[0]), a[1].sub(&b[1]), a[2].sub(&b[2])]
    }
    fn radd(a: &RV, b: &RV) -> RV {
        [a[0].add(&b[0]), a[1].add(&b[1]), a[2].add(&b[2])]
    }
    fn rscale(a: &RV, s: &R) -> RV {
        [a[0].mul(s), a[1].mul(s), a[2].mul(s)]
    }
    fn rdot(a: &RV, b: &RV) -> R {
        a[0].mul(&b[0]).add(&a[1].mul(&b[1])).add(&a[2].mul(&b[2]))
    }
    fn rcross(a: &RV, b: &RV) -> RV {
        [
            a[1].mul(&b[2]).sub(&a[2].mul(&b[1])),
            a[2].mul(&b[0]).sub(&a[0].mul(&b[2])),
            a[0].mul(&b[1]).sub(&a[1].mul(&b[0])),
        ]
    }

    /// Exact endpoint with the moving side shifted by `t` (independent of src: written from
    /// the geometry, `p = x0 + s (x1 − x0)` with `s` from the plane equation).
    fn exact_point(e: &Endpoint, t: &RV) -> RV {
        match *e {
            Endpoint::Fixed(p) => rv(p),
            Endpoint::Pierce { edge, tri, mover } => {
                let (mut x0, mut x1) = (rv(edge[0]), rv(edge[1]));
                let (mut q, mut q1, mut q2) = (rv(tri[0]), rv(tri[1]), rv(tri[2]));
                match mover {
                    Mover::Edge => {
                        x0 = radd(&x0, t);
                        x1 = radd(&x1, t);
                    }
                    Mover::Plane => {
                        q = radd(&q, t);
                        q1 = radd(&q1, t);
                        q2 = radd(&q2, t);
                    }
                }
                let n = rcross(&rsub(&q1, &q), &rsub(&q2, &q));
                let d = rsub(&x1, &x0);
                let s = rdot(&n, &rsub(&q, &x0)).div(&rdot(&n, &d));
                radd(&x0, &rscale(&d, &s))
            }
        }
    }

    fn exact_energy(ends: &[Endpoint; 2], t: &RV) -> R {
        let r = rsub(&exact_point(&ends[1], t), &exact_point(&ends[0], t));
        rdot(&r, &r)
    }

    /// The exact gradient by central difference (exact for a quadratic `E`), step 2^-64.
    fn exact_gradient(ends: &[Endpoint; 2]) -> RV {
        let z = R::int(0);
        let two_delta = R::ulp().add(&R::ulp());
        core::array::from_fn(|i| {
            let mut tp = [z.clone(), z.clone(), z.clone()];
            let mut tm = tp.clone();
            tp[i] = R::ulp();
            tm[i] = R::int(0).sub(&R::ulp());
            exact_energy(ends, &tp)
                .sub(&exact_energy(ends, &tm))
                .div(&two_delta)
        })
    }

    /// The same gradient a second way: a second central difference at twice the step agrees
    /// only if `E` is quadratic in `t` (the premise the exactness rests on).
    fn exact_gradient_2(ends: &[Endpoint; 2]) -> RV {
        let z = R::int(0);
        let d = R::ulp().add(&R::ulp());
        let four_delta = d.add(&d);
        core::array::from_fn(|i| {
            let mut tp = [z.clone(), z.clone(), z.clone()];
            let mut tm = tp.clone();
            tp[i] = d.clone();
            tm[i] = R::int(0).sub(&d);
            exact_energy(ends, &tp)
                .sub(&exact_energy(ends, &tm))
                .div(&four_delta)
        })
    }

    fn f(n: i64, d: i64) -> Fix128 {
        Fix128::from_ratio(n, d)
    }
    fn p(x: Fix128, y: Fix128, z: Fix128) -> Vec3Fix {
        Vec3Fix::new(x, y, z)
    }

    /// An X key: an edge of A pierces B (B's plane moves), an edge of B pierces A (B's edge
    /// moves across A's still plane). Coordinates with thirds and sevenths so products round.
    fn x_key() -> [Endpoint; 2] {
        let a = [
            p(f(-2, 1), f(-1, 3), f(1, 7)),
            p(f(2, 1), f(-1, 1), f(-1, 5)),
            p(f(1, 3), f(2, 1), f(1, 9)),
        ];
        let b = [
            p(f(-1, 7), f(1, 5), f(-3, 2)),
            p(f(1, 3), f(-1, 9), f(2, 1)),
            p(f(-5, 3), f(1, 11), f(1, 1)),
        ];
        [
            Endpoint::Pierce {
                edge: [a[0], a[2]],
                tri: b,
                mover: Mover::Plane,
            },
            Endpoint::Pierce {
                edge: [b[0], b[1]],
                tri: a,
                mover: Mover::Edge,
            },
        ]
    }

    /// A fold key: A and B share `s`; edge `e` of A (not containing `s`) pierces B and moves.
    fn fold_key() -> [Endpoint; 2] {
        let s = p(f(1, 3), f(1, 7), f(0, 1));
        let b = [
            s,
            p(f(2, 1), f(-1, 3), f(1, 5)),
            p(f(-1, 1), f(5, 3), f(-1, 7)),
        ];
        let e = [
            p(f(1, 5), f(-2, 3), f(-1, 1)),
            p(f(-1, 9), f(1, 1), f(3, 2)),
        ];
        [
            Endpoint::Fixed(s),
            Endpoint::Pierce {
                edge: e,
                tri: b,
                mover: Mover::Edge,
            },
        ]
    }

    fn check(name: &str, ends: &[Endpoint; 2]) {
        let (_, g) = contour_energy_gradient(ends).expect("scene has no parallel edge");
        let exact = exact_gradient(ends);
        let exact2 = exact_gradient_2(ends);
        let tracked = t_gradient(ends);
        let gs = [g.x, g.y, g.z];
        let ts = [&tracked.x, &tracked.y, &tracked.z];
        let limit = R {
            n: BigInt::one(),
            d: BigInt::one() << 40,
        };
        for i in 0..3 {
            assert!(
                exact[i].eq(&exact2[i]),
                "{name}[{i}]: E is not quadratic in t (two steps disagree)"
            );
            assert_eq!(
                ts[i].v, gs[i],
                "{name}[{i}]: the tracked mirror is not src's op sequence"
            );
            let diff = R::fix(gs[i]).sub(&exact[i]).abs();
            std::println!(
                "{name}[{i}]: g_src {:.17e} exact {:.17e} |diff| {:.3e} B_round {:.3e}",
                R::fix(gs[i]).to_f64(),
                exact[i].to_f64(),
                diff.to_f64(),
                ts[i].err.to_f64()
            );
            assert!(
                diff.le(&ts[i].err),
                "{name}[{i}]: g_src is outside its rounding bound"
            );
            assert!(
                ts[i].err.le(&limit),
                "{name}[{i}]: B_round above 2^-40 on a unit-scale scene"
            );
            assert!(
                !exact[i].n.is_zero() || i == usize::MAX,
                "{name}[{i}]: zero component, weak scene"
            );
        }
    }

    #[test]
    fn the_gradient_matches_the_exact_central_difference_on_an_x_key() {
        check("x", &x_key());
    }

    #[test]
    fn the_gradient_matches_the_exact_central_difference_on_a_fold_key() {
        check("fold", &fold_key());
    }

    #[test]
    fn an_edge_parallel_to_the_pierced_plane_has_no_gradient() {
        let a = [
            p(f(0, 1), f(0, 1), f(0, 1)),
            p(f(1, 1), f(0, 1), f(0, 1)),
            p(f(0, 1), f(1, 1), f(0, 1)),
        ];
        let edge = [p(f(0, 1), f(0, 1), f(1, 1)), p(f(1, 1), f(1, 1), f(1, 1))];
        let ends = [
            Endpoint::Pierce {
                edge,
                tri: a,
                mover: Mover::Edge,
            },
            Endpoint::Fixed(p(f(0, 1), f(0, 1), f(0, 1))),
        ];
        assert!(contour_energy_gradient(&ends).is_none());
    }
}
