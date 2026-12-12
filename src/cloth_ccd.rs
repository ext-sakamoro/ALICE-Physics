//! Continuous collision detection for the cloth: vertex–face and edge–edge pairs with both
//! primitives moving linearly over a step, and a minimum separation `delta`.
//!
//! # MODEL
//!
//! **Equations.** Positions move as `x(t) = x0 + t (x1 − x0)`, `t ∈ [0, 1]`. For a vertex–face pair
//! `(p; a, b, c)` the gap function is `F(t, u, v) = p(t) − ((1 − u − v) a(t) + u b(t) + v c(t))`
//! over `u, v ≥ 0, u + v ≤ 1`; for an edge–edge pair `(a, b; c, d)` it is
//! `F(t, u, v) = ((1 − u) a(t) + u b(t)) − ((1 − v) c(t) + v d(t))` over `u, v ∈ [0, 1]`.
//! The pair is within `delta` at `t` when some `(u, v)` has every component of `F` in
//! `[−delta, delta]` (an L∞ box, so the test depends on the axes: a rotated copy can stop up
//! to √3 earlier than the Euclidean distance would).
//!
//! `F` is multilinear in `(t, u, v)`, so over an axis-aligned box of `(t, u, v)` each
//! component takes its extremes at the 8 corners (Wang et al. 2021, Tight-Inclusion). The
//! corners are dyadic and the positions are `Fix128`, so every corner value, scaled by
//! `2^(m_t + m_uv)` (the box depths in `t` and in `(u, v)`), is an integer: it is computed
//! exactly in the wide integers of the exact pierce test, and the inclusion test is exact.
//!
//! The search keeps the including boxes in order of their start time (the deepest first among equal
//! starts, then insertion order) and splits the parameter whose range contributes more to the
//! width of the components not yet settled: `t`, or `(u, v)` together into four (Tight-Inclusion's
//! split rule; `t` on ties). The earliest box is a hit when its `t` width is at most the pair's
//! `t` tolerance `2^-k` (the coarsest width over which `F` moves at most `eps_b`, from the speed
//! bound `v` of the pair, never finer than `2^-T`, see `t_tol_depth`) and
//! each component of its `F` box is at most `eps_b` wide or lies inside `[-delta, delta]`
//! (the reference stops when all components are inside or the widest is narrow; the per-component
//! mix is a deviation that keeps the same bound). So a reported hit can be up to
//! `delta + eps_b` away in L∞ (Euclidean up to `√3 (delta + eps_b)`), and its `t_lo` is never
//! later than the true first time `t*`. How early it can be: a resolved box may hold points
//! `delta + eps_b` away, so the search can stop `eps_b / s_n` before `t*` (`s_n` the normal
//! approach speed): head-on `t* − t_lo ≤ 2^-k + eps_b / s_n`; for a grazing approach
//! (`s_n → 0`) there is no bound beyond `t_lo ≤ t*`.
//!
//! A pair already within `delta` at `t = 0` is not searched: it is [`Ccd::StartsInside`] and
//! the caller handles it. More than `max_boxes` boxes, or a split past the exact range
//! (`m_t + m_uv ≤ MAX_DEPTH_SUM`, see [`MAX_DEPTH_SUM`]), ends in [`Ccd::Capped`] with the
//! earliest unresolved `t_lo` (conservative). No friction, no normals: this decides
//! contact and its time only.
//!
//! **Units.** Positions, `delta` and `eps_b` in m (`Fix128`, L∞); `t` is the fraction of the
//! step in `[0, 1]` (non-dimensional), `u, v` barycentric (non-dimensional); `max_boxes` is a
//! count.
//!
//! **Conservation.** None to state: the test moves no position and applies no impulse, so it
//! adds or removes no mass, momentum or energy. What it guarantees is one-sided: a reported `t_lo`
//! is never later than the true first time within `delta`, and a pair reported `Clear` has no
//! `t` in `[0, 1]` within `delta` (no false negative).
//!
//! **Valid range.** Linear motion over the step; positions whose corner values fit the wide
//! integers (`m_t + m_uv ≤ MAX_DEPTH_SUM`). Outside it nothing is guessed: a split past the exact
//! range or past `max_boxes` ends in `Capped` (conservative `t_lo`), a pair within `delta` at
//! `t = 0` ends in `StartsInside` without a search.
//!
//! **Approximations.** Straight-line trajectories over the step (a rotation inside the step is
//! not followed); an L∞ box instead of the Euclidean distance; a hit may be up to
//! `delta + eps_b` away and up to `2^-k + eps_b / s_n` early (no bound for a grazing approach);
//! no friction, no normals, no response.
//!
//! **Validation.** In this file: `a_moving_triangle_passing_a_static_vertex_is_a_hit`,
//! `vertex_onto_a_static_triangle_meets_the_closed_form_time`,
//! `both_primitives_moving_meet_the_closed_form_time` (closed-form times of impact),
//! `a_grazing_approach_stops_no_later_than_contact`, `a_close_near_miss_beyond_an_edge_is_clear`,
//! `a_small_eps_b_face_approach_stays_within_the_box_bound`,
//! `a_pair_starting_inside_delta_is_named_and_not_searched`, `a_small_budget_caps_conservatively`,
//! `corner_values_are_exact_at_the_depth_bound` and
//! `the_ensemble_has_no_false_negative_and_a_bounded_error_side` (the error side against an
//! independent sampled distance). The cloth's use of it: `tests/analytic_cloth_ccd_offenders.rs`.
//!
//! **Tiers.** L0 only: no lighter tier.

use super::exact_wide::Wide;
use crate::math::{Fix128, Vec3Fix};
#[cfg(not(feature = "std"))]
use alloc::collections::BinaryHeap;
#[cfg(not(feature = "std"))]
use alloc::vec::Vec;
use core::cmp::Reverse;
#[cfg(feature = "std")]
use std::collections::BinaryHeap;

/// The largest `m_t + m_uv` whose corner values fit the wide integers: a corner value times
/// `2^(m_t + m_uv)` has at most `127 + m_t + m_uv + 5` bits (a `Fix128` raw magnitude, the
/// two scales, at most 16 summed terms and the sign) and the wide type holds 511.
pub(super) const MAX_DEPTH_SUM: u32 = 379;

/// The deepest split in `t` (the start times are ordered as 64-bit fractions).
const MAX_T_DEPTH: u32 = 64;

/// The outcome of one pair.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Ccd {
    /// Never within `delta` during the step.
    Clear,
    /// Already within `delta` at `t = 0`; not searched.
    StartsInside,
    /// First within `delta` at or after `t_lo` (and `t_lo` is never later than the true time).
    Hit { t_lo: Fix128 },
    /// The box budget or the exact range ran out; `t_lo` is the earliest unresolved start.
    Capped { t_lo: Fix128 },
}

/// The search settings.
#[derive(Clone, Copy, Debug)]
pub(super) struct CcdParams {
    /// Minimum separation (L∞), `≥ 0`.
    pub delta: Fix128,
    /// Largest `F` box width of a resolved hit, `> 0`.
    pub eps_b: Fix128,
    /// The finest resolution in `t` (`≤ 64`): a pair resolves `t` to `2^-k`, the coarsest width
    /// over which `F` moves at most `eps_b` (see [`t_tol_depth`]), but never finer than `2^-t_depth`.
    pub t_depth: u32,
    /// Box budget per pair.
    pub max_boxes: usize,
}

#[derive(Clone, Copy)]
enum Kind {
    VertexFace,
    EdgeEdge,
}

/// One box of the search: `t ∈ [kt, kt + 1] / 2^mt`, `u ∈ [ku, ku + 1] / 2^muv`, same for `v`.
struct SearchBox {
    kt: u128,
    mt: u32,
    ku: Wide,
    kv: Wide,
    muv: u32,
}

/// The four moving points of a pair: `[start, end]` each.
type Moving = [[Vec3Fix; 2]; 4];

fn comp(v: Vec3Fix, k: usize) -> Fix128 {
    match k {
        0 => v.x,
        1 => v.y,
        _ => v.z,
    }
}

/// `2^mt · x(kt / 2^mt)` of one component, exactly.
fn at_t(x: [Vec3Fix; 2], k: usize, kt: u128, mt: u32) -> Option<Wide> {
    let x0 = Wide::from_raw(comp(x[0], k));
    let dx = Wide::diff(comp(x[1], k), comp(x[0], k));
    Some(x0.shl(mt)?.add(&dx.mul(&Wide::from_u128(kt))))
}

/// A corner of a search box: `t = kt / 2^mt`, `u = ku / 2^muv`, `v = kv / 2^muv`.
struct CornerAt<'a> {
    kt: u128,
    mt: u32,
    ku: &'a Wide,
    kv: &'a Wide,
    muv: u32,
}

/// `2^(mt + muv) · F` at the corner, of one component, exactly.
fn corner(kind: Kind, pts: &Moving, k: usize, at: &CornerAt<'_>) -> Option<Wide> {
    let CornerAt {
        kt,
        mt,
        ku,
        kv,
        muv,
    } = *at;
    let one = Wide::from_u128(1).shl(muv)?;
    let q: Vec<Wide> = pts
        .iter()
        .map(|&x| at_t(x, k, kt, mt))
        .collect::<Option<Vec<_>>>()?;
    let v = match kind {
        // p − ((1 − u − v) a + u b + v c)
        Kind::VertexFace => {
            let w = one.sub(ku).sub(kv);
            q[0].mul(&one)
                .sub(&w.mul(&q[1]))
                .sub(&ku.mul(&q[2]))
                .sub(&kv.mul(&q[3]))
        }
        // ((1 − u) a + u b) − ((1 − v) c + v d)
        Kind::EdgeEdge => one
            .sub(ku)
            .mul(&q[0])
            .add(&ku.mul(&q[1]))
            .sub(&one.sub(kv).mul(&q[2]))
            .sub(&kv.mul(&q[3])),
    };
    // keep the result inside the exact range (the shl headroom rule)
    v.shl(0)
}

/// The 8 corner values of `b` per component, scaled by `2^(mt + muv)`, indexed
/// `4·t + 2·u + v` (0 = low end, 1 = high end); with `t_fixed` the t-high corners repeat t-low.
fn corner_values(kind: Kind, pts: &Moving, b: &SearchBox, t_fixed: bool) -> Option<[[Wide; 8]; 3]> {
    let one = Wide::from_u128(1);
    let (ku1, kv1) = (b.ku.add(&one), b.kv.add(&one));
    let zero = Wide::from_u128(0);
    let mut out = [[zero; 8]; 3];
    for (k, vals) in out.iter_mut().enumerate() {
        for ti in 0..2usize {
            let kt = if t_fixed { b.kt } else { b.kt + ti as u128 };
            for (ui, ku) in [&b.ku, &ku1].into_iter().enumerate() {
                for (vi, kv) in [&b.kv, &kv1].into_iter().enumerate() {
                    vals[4 * ti + 2 * ui + vi] = corner(
                        kind,
                        pts,
                        k,
                        &CornerAt {
                            kt,
                            mt: b.mt,
                            ku,
                            kv,
                            muv: b.muv,
                        },
                    )?;
                }
            }
        }
    }
    Some(out)
}

fn min_max(vals: &[Wide]) -> (Wide, Wide) {
    let mut lo = vals[0];
    let mut hi = vals[0];
    for c in &vals[1..] {
        if c.cmp_value(&lo).is_lt() {
            lo = *c;
        }
        if c.cmp_value(&hi).is_gt() {
            hi = *c;
        }
    }
    (lo, hi)
}

fn abs_diff(a: &Wide, b: &Wide) -> Wide {
    let d = a.sub(b);
    if d.is_negative() {
        d.neg()
    } else {
        d
    }
}

/// Split `t` or `(u, v)`? (Wang et al. 2021, Tight-Inclusion: the parameter whose range
/// contributes more to the width of the `F` box.) Over the components that are not settled,
/// the `t` contribution is the largest `|F(t_hi) − F(t_lo)|` at a fixed `(u, v)` corner and the
/// `(u, v)` contribution the largest spread over the `(u, v)` corners at a fixed `t`; `t` on ties.
fn split_t_by_contribution(vals: &[[Wide; 8]; 3], settled: [bool; 3]) -> bool {
    let zero = Wide::from_u128(0);
    let (mut ct, mut cuv) = (zero, zero);
    for (k, v) in vals.iter().enumerate() {
        if settled[k] {
            continue;
        }
        for c in 0..4 {
            let d = abs_diff(&v[4 + c], &v[c]);
            if d.cmp_value(&ct).is_gt() {
                ct = d;
            }
        }
        for ti in 0..2 {
            let (lo, hi) = min_max(&v[4 * ti..4 * ti + 4]);
            let d = hi.sub(&lo);
            if d.cmp_value(&cuv).is_gt() {
                cuv = d;
            }
        }
    }
    ct.cmp_value(&cuv).is_ge()
}

fn in_domain(kind: Kind, b: &SearchBox) -> Option<bool> {
    match kind {
        Kind::EdgeEdge => Some(true),
        // the box's lowest corner must satisfy u + v ≤ 1
        Kind::VertexFace => Some(
            b.ku.add(&b.kv)
                .cmp_value(&Wide::from_u128(1).shl(b.muv)?)
                .is_le(),
        ),
    }
}

/// Does `[lo, hi]` meet `[−r, r]` (all scaled alike)?
fn meets(lo: &Wide, hi: &Wide, r: &Wide) -> bool {
    !(lo.cmp_value(r).is_gt() || hi.cmp_value(&r.neg()).is_lt())
}

/// Is `[lo, hi]` inside `[−r, r]`?
fn inside(lo: &Wide, hi: &Wide, r: &Wide) -> bool {
    lo.cmp_value(&r.neg()).is_ge() && hi.cmp_value(r).is_le()
}

enum Verdict {
    Out,
    Resolved,
    Open,
}

fn judge(
    kind: Kind,
    vals: &[[Wide; 8]; 3],
    b: &SearchBox,
    p: &CcdParams,
    t_done: bool,
) -> Option<(Verdict, [bool; 3])> {
    if !in_domain(kind, b)? {
        return Some((Verdict::Out, [true; 3]));
    }
    let fb: [(Wide, Wide); 3] = [min_max(&vals[0]), min_max(&vals[1]), min_max(&vals[2])];
    let s = b.mt + b.muv;
    let r = Wide::from_raw(p.delta).shl(s)?;
    let e = Wide::from_raw(p.eps_b).shl(s)?;
    if !fb.iter().all(|(lo, hi)| meets(lo, hi, &r)) {
        return Some((Verdict::Out, [true; 3]));
    }
    // resolved per component: each one is either at most eps_b wide or inside the delta box, so
    // every point of the box is within delta + eps_b in every component (near a face only the
    // normal component needs the fine resolution; the tangential ones are inside the box early)
    let settled = fb.map(|(lo, hi)| hi.sub(&lo).cmp_value(&e).is_le() || inside(&lo, &hi, &r));
    let all = settled.iter().all(|&x| x);
    Some((
        if t_done && all {
            Verdict::Resolved
        } else {
            Verdict::Open
        },
        settled,
    ))
}

/// May a box be split to depth sum `depth_next`? (the exact range, [`MAX_DEPTH_SUM`])
fn split_allowed(depth_next: u32) -> bool {
    depth_next <= MAX_DEPTH_SUM
}

fn t_lo_fix(b: &SearchBox) -> Fix128 {
    Fix128::from_raw(0, (b.kt << (MAX_T_DEPTH - b.mt)) as u64)
}

/// The search over `(t, u, v)` (or over `(u, v)` at `t = 0` when `t_fixed`). `Some(t_lo)` of
/// the first resolved box, `None` when every box is out; `Err(t_lo)` on the cap.
fn inf_norm(d: Vec3Fix) -> Fix128 {
    let a = |x: Fix128| {
        if x < Fix128::ZERO {
            Fix128::ZERO - x
        } else {
            x
        }
    };
    let (x, y, z) = (a(d.x), a(d.y), a(d.z));
    let m = if x > y { x } else { y };
    if m > z {
        m
    } else {
        z
    }
}

/// The `t` resolution of a pair, as a depth `k`: the smallest `k ≤ min(t_depth, 64)` with
/// `v · 2^-k ≤ eps_b`, where `v` bounds `|dF/dt|` in L∞ (vertex–face: `|Δp| + max |Δa, Δb, Δc|`;
/// edge–edge: `max |Δa, Δb| + max |Δc, Δd|`; `F` is a point minus a convex combination, so it
/// moves at most `v` over `t ∈ [0, 1]`). Over a box `2^-k` wide in `t`, `F` changes by at most
/// `eps_b` in `t` (Tight-Inclusion's per-variable tolerance from the distance tolerance).
fn t_tol_depth(kind: Kind, pts: &Moving, p: &CcdParams) -> u32 {
    let d = |m: [Vec3Fix; 2]| inf_norm(m[1] - m[0]);
    let mx = |a: Fix128, b: Fix128| if a > b { a } else { b };
    let v = match kind {
        Kind::VertexFace => d(pts[0]) + mx(d(pts[1]), mx(d(pts[2]), d(pts[3]))),
        Kind::EdgeEdge => mx(d(pts[0]), d(pts[1])) + mx(d(pts[2]), d(pts[3])),
    };
    let cap = p.t_depth.min(MAX_T_DEPTH);
    let (vw, ew) = (Wide::from_raw(v), Wide::from_raw(p.eps_b));
    for k in 0..cap {
        match ew.shl(k) {
            Some(e) if vw.cmp_value(&e).is_le() => return k,
            _ => {}
        }
    }
    cap
}

fn search(
    kind: Kind,
    pts: &Moving,
    p: &CcdParams,
    t_fixed: bool,
    popped: &mut usize,
) -> Result<Option<Fix128>, Fix128> {
    let t_depth = t_tol_depth(kind, pts, p);
    let root = SearchBox {
        kt: 0,
        mt: 0,
        ku: Wide::from_u128(0),
        kv: Wide::from_u128(0),
        muv: 0,
    };
    let mut boxes: Vec<SearchBox> = Vec::new();
    // (start time as a 64-bit fraction, depth sum counted down, insertion order): earliest first,
    // and among boxes with the same start the deepest first, so one box near contact is refined to
    // its resolution instead of every including sibling at that start (resting contact includes a
    // whole patch of (u, v) at once); any box with an earlier start is still popped first, so the
    // returned start stays conservative
    let mut queue: BinaryHeap<Reverse<(u128, u32, usize)>> = BinaryHeap::new();
    let push = |b: SearchBox,
                boxes: &mut Vec<SearchBox>,
                queue: &mut BinaryHeap<Reverse<(u128, u32, usize)>>| {
        let key = b.kt << (MAX_T_DEPTH - b.mt);
        let depth = b.mt + b.muv;
        queue.push(Reverse((key, u32::MAX - depth, boxes.len())));
        boxes.push(b);
    };
    push(root, &mut boxes, &mut queue);
    while let Some(Reverse((_, _, id))) = queue.pop() {
        let b = &boxes[id];
        let t_done = t_fixed || b.mt >= t_depth;
        *popped += 1;
        let Some(vals) = corner_values(kind, pts, b, t_fixed) else {
            return Err(t_lo_fix(b));
        };
        let Some((v, settled)) = judge(kind, &vals, b, p, t_done) else {
            return Err(t_lo_fix(b));
        };
        match v {
            Verdict::Out => continue,
            Verdict::Resolved => return Ok(Some(t_lo_fix(b))),
            Verdict::Open => {}
        }
        // split the parameter that contributes more to the width of the unsettled components
        // (t on ties; t only while it is searched and below 64; t alone once everything else is
        // settled and only the resolution in t is missing)
        let all_settled = settled.iter().all(|&x| x);
        let split_t = !t_fixed
            && b.mt < MAX_T_DEPTH
            && (all_settled || split_t_by_contribution(&vals, settled));
        if !split_allowed(b.mt + b.muv + 1) || boxes.len() + 4 > p.max_boxes {
            return Err(t_lo_fix(b));
        }
        let (kt, mt, ku, kv, muv) = (b.kt, b.mt, b.ku, b.kv, b.muv);
        if split_t {
            for d in 0..2u128 {
                push(
                    SearchBox {
                        kt: 2 * kt + d,
                        mt: mt + 1,
                        ku,
                        kv,
                        muv,
                    },
                    &mut boxes,
                    &mut queue,
                );
            }
        } else {
            let two = Wide::from_u128(2);
            let one = Wide::from_u128(1);
            for (du, dv) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
                let mut nu = ku.mul(&two);
                let mut nv = kv.mul(&two);
                if du == 1 {
                    nu = nu.add(&one);
                }
                if dv == 1 {
                    nv = nv.add(&one);
                }
                push(
                    SearchBox {
                        kt,
                        mt,
                        ku: nu,
                        kv: nv,
                        muv: muv + 1,
                    },
                    &mut boxes,
                    &mut queue,
                );
            }
        }
    }
    Ok(None)
}

fn run(kind: Kind, pts: Moving, p: &CcdParams) -> Ccd {
    run_counted(kind, pts, p).0
}

/// [`run`] and the number of boxes popped over both searches (for the tests' cost bounds).
fn run_counted(kind: Kind, pts: Moving, p: &CcdParams) -> (Ccd, usize) {
    let mut popped = 0usize;
    let r = run_inner(kind, pts, p, &mut popped);
    (r, popped)
}

fn run_inner(kind: Kind, pts: Moving, p: &CcdParams, popped: &mut usize) -> Ccd {
    match search(kind, &pts, p, true, popped) {
        Ok(Some(_)) => return Ccd::StartsInside,
        Err(t) => return Ccd::Capped { t_lo: t },
        Ok(None) => {}
    }
    match search(kind, &pts, p, false, popped) {
        Ok(Some(t_lo)) => Ccd::Hit { t_lo },
        Ok(None) => Ccd::Clear,
        Err(t_lo) => Ccd::Capped { t_lo },
    }
}

/// Vertex `p` against triangle `(a, b, c)`, each given as `[start, end]`.
pub(super) fn vertex_face(
    p: [Vec3Fix; 2],
    a: [Vec3Fix; 2],
    b: [Vec3Fix; 2],
    c: [Vec3Fix; 2],
    params: &CcdParams,
) -> Ccd {
    run(Kind::VertexFace, [p, a, b, c], params)
}

/// Edge `(a, b)` against edge `(c, d)`, each point given as `[start, end]`.
pub(super) fn edge_edge(
    a: [Vec3Fix; 2],
    b: [Vec3Fix; 2],
    c: [Vec3Fix; 2],
    d: [Vec3Fix; 2],
    params: &CcdParams,
) -> Ccd {
    run(Kind::EdgeEdge, [a, b, c, d], params)
}

#[cfg(test)]
mod ccd_tests {
    use super::*;
    extern crate std;
    use std::vec::Vec;

    fn q(n: i64, d: i64) -> Fix128 {
        Fix128::from_ratio(n, d)
    }
    /// A point with coordinates `n / 64`.
    fn v(x: i64, y: i64, z: i64) -> Vec3Fix {
        Vec3Fix::new(q(x, 64), q(y, 64), q(z, 64))
    }
    fn still(p: Vec3Fix) -> [Vec3Fix; 2] {
        [p, p]
    }
    fn params(delta: Fix128) -> CcdParams {
        let eps_b = if delta.is_zero() {
            Fix128::from_raw(0, 1 << 24)
        } else {
            delta / Fix128::from_int(16)
        };
        CcdParams {
            delta,
            eps_b,
            t_depth: 20,
            max_boxes: 4096,
        }
    }
    fn t_of(r: Ccd) -> Fix128 {
        match r {
            Ccd::Hit { t_lo } | Ccd::Capped { t_lo } => t_lo,
            other => panic!("expected a time, got {other:?}"),
        }
    }
    const TW: u64 = 1 << 44; // 2^-20 as a raw fraction

    // ---- independent reference: f64 closest points (Ericson, Real-Time Collision Detection 5.1.5 / 5.1.9)
    type P = [f64; 3];
    fn f(p: Vec3Fix) -> P {
        [p.x.to_f64(), p.y.to_f64(), p.z.to_f64()]
    }
    fn sub(a: P, b: P) -> P {
        [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
    }
    fn dot(a: P, b: P) -> f64 {
        a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
    }
    fn lerp(a: P, b: P, t: f64) -> P {
        [
            a[0] + (b[0] - a[0]) * t,
            a[1] + (b[1] - a[1]) * t,
            a[2] + (b[2] - a[2]) * t,
        ]
    }
    fn add_s(a: P, d: P, s: f64) -> P {
        [a[0] + d[0] * s, a[1] + d[1] * s, a[2] + d[2] * s]
    }
    fn point_tri(p: P, a: P, b: P, c: P) -> f64 {
        let (ab, ac, ap) = (sub(b, a), sub(c, a), sub(p, a));
        let (d1, d2) = (dot(ab, ap), dot(ac, ap));
        let near = |x: P| dot(sub(p, x), sub(p, x)).sqrt();
        if d1 <= 0.0 && d2 <= 0.0 {
            return near(a);
        }
        let bp = sub(p, b);
        let (d3, d4) = (dot(ab, bp), dot(ac, bp));
        if d3 >= 0.0 && d4 <= d3 {
            return near(b);
        }
        let vc = d1 * d4 - d3 * d2;
        if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
            return near(add_s(a, ab, d1 / (d1 - d3)));
        }
        let cp = sub(p, c);
        let (d5, d6) = (dot(ab, cp), dot(ac, cp));
        if d6 >= 0.0 && d5 <= d6 {
            return near(c);
        }
        let vb = d5 * d2 - d1 * d6;
        if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
            return near(add_s(a, ac, d2 / (d2 - d6)));
        }
        let va = d3 * d6 - d5 * d4;
        if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
            return near(add_s(b, sub(c, b), (d4 - d3) / ((d4 - d3) + (d5 - d6))));
        }
        let den = 1.0 / (va + vb + vc);
        near(add_s(add_s(a, ab, vb * den), ac, vc * den))
    }
    fn seg_seg(p1: P, q1: P, p2: P, q2: P) -> f64 {
        let (d1, d2, r) = (sub(q1, p1), sub(q2, p2), sub(p1, p2));
        let (a, e, f2) = (dot(d1, d1), dot(d2, d2), dot(d2, r));
        let clamp = |x: f64| x.clamp(0.0, 1.0);
        let (s, t);
        if a <= 1e-30 && e <= 1e-30 {
            return dot(r, r).sqrt();
        }
        if a <= 1e-30 {
            s = 0.0;
            t = clamp(f2 / e);
        } else {
            let c = dot(d1, r);
            if e <= 1e-30 {
                t = 0.0;
                s = clamp(-c / a);
            } else {
                let b = dot(d1, d2);
                let den = a * e - b * b;
                let mut s0 = if den > 1e-30 {
                    clamp((b * f2 - c * e) / den)
                } else {
                    0.0
                };
                let mut t0 = (b * s0 + f2) / e;
                if t0 < 0.0 {
                    t0 = 0.0;
                    s0 = clamp(-c / a);
                } else if t0 > 1.0 {
                    t0 = 1.0;
                    s0 = clamp((b - c) / a);
                }
                s = s0;
                t = t0;
            }
        }
        let (c1, c2) = (add_s(p1, d1, s), add_s(p2, d2, t));
        dot(sub(c1, c2), sub(c1, c2)).sqrt()
    }
    /// Euclidean distance of the pair at `t` (independent of the CCD code).
    fn dist(kind: Kind, pts: &Moving, t: f64) -> f64 {
        let x: Vec<P> = pts.iter().map(|m| lerp(f(m[0]), f(m[1]), t)).collect();
        match kind {
            Kind::VertexFace => point_tri(x[0], x[1], x[2], x[3]),
            Kind::EdgeEdge => seg_seg(x[0], x[1], x[2], x[3]),
        }
    }

    /// Oracle 1 (0d item 1): a triangle sweeping through a static vertex is a hit at the
    /// crossing time, while the chord test against the end triangle sees nothing (zero chord).
    #[test]
    fn a_moving_triangle_passing_a_static_vertex_is_a_hit() {
        let p = v(-32, -32, 0);
        let tri = [
            [v(-128, -128, -64), v(-128, -128, 64)],
            [v(128, -128, -64), v(128, -128, 64)],
            [v(-128, 128, -64), v(-128, 128, 64)],
        ];
        // precondition (independent reference): the vertex lies inside the triangle's span, so
        // the crossing at t = 1/2 is a true pierce, not a near miss beyond an edge
        let mid = |m: [Vec3Fix; 2]| lerp(f(m[0]), f(m[1]), 0.5);
        assert_eq!(point_tri(f(p), mid(tri[0]), mid(tri[1]), mid(tri[2])), 0.0);
        let r = vertex_face(still(p), tri[0], tri[1], tri[2], &params(Fix128::ZERO));
        let t = t_of(r);
        assert!(matches!(r, Ccd::Hit { .. }), "{r:?}");
        assert!(
            t <= q(1, 2) && q(1, 2) - t <= Fix128::from_raw(0, TW),
            "t_lo {t:?}"
        );
        assert_eq!(
            super::super::segment_pierces_triangle(p, p, tri[0][1], tri[1][1], tri[2][1]),
            None,
            "the chord test sees it"
        );
    }

    /// Oracle 3: closed-form time of impact, vertex falling onto a static triangle: gap
    /// 1 − 2t, minimum separation 1/4, so t* = 3/8.
    #[test]
    fn vertex_onto_a_static_triangle_meets_the_closed_form_time() {
        let p = [v(-32, -32, 64), v(-32, -32, -64)];
        let (a, b, c) = (
            still(v(-128, -128, 0)),
            still(v(128, -128, 0)),
            still(v(-128, 128, 0)),
        );
        // precondition: the vertex is over the face, farther than delta from every edge line
        // (otherwise the L-infinity gap to an edge could set the time instead of the face)
        let foot = [p[0].x.to_f64(), p[0].y.to_f64(), 0.0];
        assert_eq!(point_tri(foot, f(a[0]), f(b[0]), f(c[0])), 0.0);
        assert!(foot[0] + 2.0 > 0.25 && foot[1] + 2.0 > 0.25 && -(foot[0] + foot[1]) / 2.0 > 0.25);
        // this pair is resolved by the per-component rule: the tangential components are inside
        // [-delta, delta] while only the normal one is narrowed (the deviation from the reference
        // stop rule that MODEL states); the box count is bounded so a regression shows as a number
        let (r, popped) = run_counted(Kind::VertexFace, [p, a, b, c], &params(q(1, 4)));
        std::eprintln!("ccd boxes popped: {popped}");
        assert!(popped <= 700, "boxes popped {popped} (Tight-Inclusion split measured 545; the coarser-first split needs over 950)");
        let (t, star) = (t_of(r), q(3, 8));
        assert!(matches!(r, Ccd::Hit { .. }), "{r:?}");
        assert!(
            // t* − t_lo ≤ t_tol + eps_b / s_n: 2^-7 + (1/64) / 2 = 1/64 (head-on, s_n = 2)
            t <= star && star - t <= q(1, 64),
            "t_lo {:?} vs 3/8",
            t.to_f64()
        );
    }

    /// Oracle 4: both primitives moving toward each other: gap 1 − 2t, t* = 3/8.
    #[test]
    fn both_primitives_moving_meet_the_closed_form_time() {
        let p = [v(-32, -32, 64), v(-32, -32, 0)];
        let (a, b, c) = (
            [v(-128, -128, 0), v(-128, -128, 64)],
            [v(128, -128, 0), v(128, -128, 64)],
            [v(-128, 128, 0), v(-128, 128, 64)],
        );
        // this pair is resolved by the per-component rule: the tangential components are inside
        // [-delta, delta] while only the normal one is narrowed (the deviation from the reference
        // stop rule that MODEL states); the box count is bounded so a regression shows as a number
        let (r, popped) = run_counted(Kind::VertexFace, [p, a, b, c], &params(q(1, 4)));
        std::eprintln!("ccd boxes popped: {popped}");
        assert!(popped <= 700, "boxes popped {popped} (Tight-Inclusion split measured 545; the coarser-first split needs over 950)");
        let (t, star) = (t_of(r), q(3, 8));
        assert!(matches!(r, Ccd::Hit { .. }), "{r:?}");
        assert!(
            // t* − t_lo ≤ t_tol + eps_b / s_n: 2^-7 + (1/64) / 2 = 1/64 (head-on, s_n = 2)
            t <= star && star - t <= q(1, 64),
            "t_lo {:?} vs 3/8",
            t.to_f64()
        );
    }

    /// Oracle 2 and 10: parallel edges sliding together at a constant gap: clear above
    /// delta + 2 eps_b, inside from the start below delta.
    #[test]
    fn parallel_sliding_edges_follow_the_gap() {
        let pr = params(q(1, 4));
        let slide = |p: Vec3Fix| [p, p + v(64, 0, 0)];
        let edge = |y: Fix128| {
            let (a, b) = (
                Vec3Fix::new(q(-1, 1), y, Fix128::ZERO),
                Vec3Fix::new(Fix128::ONE, y, Fix128::ZERO),
            );
            (slide(a), slide(b))
        };
        let (a, b) = edge(Fix128::ZERO);
        let (c, d) = edge(pr.delta + pr.eps_b + pr.eps_b);
        assert_eq!(edge_edge(a, b, c, d, &pr), Ccd::Clear);
        let (c, d) = edge(q(1, 8));
        assert_eq!(edge_edge(a, b, c, d, &pr), Ccd::StartsInside);
    }

    /// Grazing approach (0d item 23): normal speed 0.1 while the vertex slides at 1.5 over
    /// the face, so the stop may come up to eps_b / s_n early; only the conservative side is
    /// asserted, and how early it stops is printed (it is what shrinks a caller's step fraction).
    #[test]
    fn a_grazing_approach_stops_no_later_than_contact() {
        let pr = params(q(1, 4));
        let p = [v(-96, -64, 19), v(0, -64, 13)]; // z 0.297 -> 0.203, slides x -1.5 -> 0
        let (a, b, c) = (
            still(v(-128, -128, 0)),
            still(v(128, -128, 0)),
            still(v(-128, 128, 0)),
        );
        // precondition: the foot stays over the face, farther than delta from every edge line
        for foot in [[-1.5, -1.0, 0.0], [0.0, -1.0, 0.0]] {
            assert_eq!(point_tri(foot, f(a[0]), f(b[0]), f(c[0])), 0.0);
        }
        let (r, popped) = run_counted(Kind::VertexFace, [p, a, b, c], &pr);
        // z(t) = 19/64 - 6t/64 reaches 1/4 = 16/64 at t* = 1/2
        let star = q(1, 2);
        let t = t_of(r);
        std::eprintln!(
            "ccd grazing: t* - t_lo = {} (popped {popped})",
            (star - t).to_f64()
        );
        assert!(t <= star, "{r:?}");
    }

    /// The t tolerance of a pair: the coarsest 2^-k with v 2^-k <= eps_b, capped at t_depth.
    #[test]
    fn the_t_tolerance_follows_speed_and_eps_b() {
        let k = |pts: Moving, eps_b: Fix128, t_depth: u32| {
            t_tol_depth(
                Kind::VertexFace,
                &pts,
                &CcdParams {
                    delta: Fix128::ZERO,
                    eps_b,
                    t_depth,
                    max_boxes: 1,
                },
            )
        };
        let o = v(0, 0, 0);
        let moving = |dz: i64| -> Moving { [[o, v(0, 0, dz)], still(o), still(o), still(o)] };
        let e = q(1, 64);
        assert_eq!(k(moving(0), e, 20), 0, "no motion");
        assert_eq!(k(moving(128), e, 20), 7, "v 2: 2/128 <= 1/64");
        assert_eq!(
            k(moving(96), e, 20),
            7,
            "v 1.5: 1.5/64 > 1/64, 1.5/128 <= 1/64"
        );
        assert_eq!(k(moving(192), e, 20), 8, "v 3: 3/128 > 1/64, 3/256 <= 1/64");
        assert_eq!(
            k(moving(128), Fix128::from_raw(0, 1 << 24), 20),
            20,
            "capped at t_depth"
        );
    }

    /// The returned time is the start of the resolved box, not a point inside it: with
    /// delta 0 and a non-dyadic contact time t* = 1/3 (vertex from z = 1 to z = -2 through a
    /// static face), t_lo <= t* and t* - t_lo <= 2^-20 (eps_b / s_n is negligible here).
    #[test]
    fn the_returned_time_is_the_box_start_at_a_non_dyadic_contact() {
        let p = [v(-32, -32, 64), v(-32, -32, -128)];
        let (a, b, c) = (
            still(v(-128, -128, 0)),
            still(v(128, -128, 0)),
            still(v(-128, 128, 0)),
        );
        assert_eq!(point_tri([-0.5, -0.5, 0.0], f(a[0]), f(b[0]), f(c[0])), 0.0);
        let r = vertex_face(p, a, b, c, &params(Fix128::ZERO));
        let (t, star) = (t_of(r), q(1, 3));
        assert!(matches!(r, Ccd::Hit { .. }), "{r:?}");
        assert!(
            t <= star && star - t <= Fix128::from_raw(0, TW),
            "t_lo {:?} vs 1/3",
            t.to_f64()
        );
    }

    /// A near miss is clear: the vertex passes through the face plane beyond the hypotenuse at
    /// an L-infinity gap delta + 4 eps_b from the triangle (0.3125 > 1/4 + 1/64), so the pair
    /// is never within delta + eps_b; stopping on the t width alone (without the per-component
    /// settle test) would report a hit from a box that is wide in (u, v).
    #[test]
    fn a_near_miss_beyond_an_edge_is_clear() {
        let pr = params(q(1, 4));
        let p = [v(20, 20, 64), v(20, 20, -64)];
        let (a, b, c) = (
            still(v(-128, -128, 0)),
            still(v(128, -128, 0)),
            still(v(-128, 128, 0)),
        );
        // precondition: the foot (0.3125, 0.3125) is outside, L-infinity gap (x + y) / 2 = 0.3125
        assert!(point_tri([0.3125, 0.3125, 0.0], f(a[0]), f(b[0]), f(c[0])) > 0.4);
        assert_eq!(vertex_face(p, a, b, c, &pr), Ccd::Clear);
    }

    /// A closer near miss, at an L-infinity gap of delta + 1.5 eps_b (35/128 = 0.2734 >
    /// 1/4 + 1/64 = 0.2656): still never within delta + eps_b, so clear.
    #[test]
    fn a_close_near_miss_beyond_an_edge_is_clear() {
        let pr = params(q(1, 4));
        let x = q(35, 128);
        let p = [
            Vec3Fix::new(x, x, Fix128::ONE),
            Vec3Fix::new(x, x, Fix128::ZERO - Fix128::ONE),
        ];
        let (a, b, c) = (
            still(v(-128, -128, 0)),
            still(v(128, -128, 0)),
            still(v(-128, 128, 0)),
        );
        // precondition: L-infinity gap (x + y) / 2 = 35/128 lies strictly between delta + eps_b and delta + 2 eps_b
        let gap = (x + x).to_f64() / 2.0;
        assert!(
            gap > 0.25 + 1.0 / 64.0 && gap < 0.25 + 2.0 / 64.0,
            "gap {gap}"
        );
        assert_eq!(vertex_face(p, a, b, c, &pr), Ccd::Clear);
    }

    /// The split rule decides the cost at a small eps_b: vertex onto a face with delta 1/4 and
    /// eps_b = delta / 256 = 1/1024 (t resolution 2^-11). Measured: Tight-Inclusion's split 7,394 boxes,
    /// coarser-variable-first 53,773 (same answer); the bound pins the reference rule.
    #[test]
    fn a_small_eps_b_face_approach_stays_within_the_box_bound() {
        let delta = q(1, 4);
        let pr = CcdParams {
            delta,
            eps_b: delta / Fix128::from_int(256),
            t_depth: 20,
            max_boxes: 1 << 16,
        };
        let p = [v(-32, -32, 64), v(-32, -32, -64)];
        let (a, b, c) = (
            still(v(-128, -128, 0)),
            still(v(128, -128, 0)),
            still(v(-128, 128, 0)),
        );
        let (r, popped) = run_counted(Kind::VertexFace, [p, a, b, c], &pr);
        std::eprintln!("ccd boxes popped (small eps_b): {popped}");
        assert!(matches!(r, Ccd::Hit { .. }), "{r:?}");
        let (t, star) = (t_of(r), q(3, 8));
        // t* - t_lo <= 2^-11 + eps_b / s_n = 2^-11 + 2^-11 = 2^-10
        assert!(
            t <= star && star - t <= Fix128::from_raw(0, 1 << 54),
            "t_lo {:?}",
            t.to_f64()
        );
        assert!(popped <= 10_000, "boxes popped {popped}");
    }

    /// Item 35 rev 18, Z4 CHANGE 3: a pair with zero motion (start and end equal bit for bit, as a
    /// frozen zone leaves it) is `Clear` above `delta` and `StartsInside` at or below it, never
    /// `Hit` and never `Capped`, so a round whose pairs all sit in frozen zones forms no zone.
    /// The scene keeps the normal component of `F` exact: a flat triangle in `z = 0` with the
    /// vertex above its interior (vf), and an edge along x in `z = 0` under an edge along y at
    /// height `d` (ee). The `F` box's z component is then `[d, d]` at every `(t, u, v)`, so the
    /// boundary at `delta` is decided by the comparison itself, one raw unit either side.
    #[test]
    fn a_pair_with_zero_motion_is_clear_above_delta_and_starts_inside_at_or_below() {
        let delta = q(1, 4);
        let pr = params(delta);
        let ulp = Fix128::from_raw(0, 1);
        let (a, b, c) = (
            still(v(-128, -128, 0)),
            still(v(128, -128, 0)),
            still(v(-128, 128, 0)),
        );
        let (e0, e1) = (still(v(-128, -32, 0)), still(v(128, -32, 0)));
        let cases = [
            (delta + ulp, Ccd::Clear),
            (delta, Ccd::StartsInside),
            (delta - ulp, Ccd::StartsInside),
        ];
        let mut compared = 0;
        for (d, want) in cases {
            let p = Vec3Fix::new(q(-32, 64), q(-32, 64), d);
            let got = vertex_face(still(p), a, b, c, &pr);
            assert_eq!(got, want, "vf at height delta {:+e}", (d - delta).to_f64());
            let (f0, f1) = (
                still(Vec3Fix::new(q(-32, 64), q(-128, 64), d)),
                still(Vec3Fix::new(q(-32, 64), q(128, 64), d)),
            );
            let got = edge_edge(e0, e1, f0, f1, &pr);
            assert_eq!(got, want, "ee at height delta {:+e}", (d - delta).to_f64());
            compared += 2;
        }
        assert_eq!(compared, 6);
    }

    /// Oracle 9 (0d item 17): a pair already within delta at t = 0 is not searched.
    #[test]
    fn a_pair_starting_inside_delta_is_named_and_not_searched() {
        let pr = params(q(1, 4));
        let p = [v(-32, -32, 8), v(-32, -32, 64)]; // starts at delta / 2, moves away
        let (a, b, c) = (
            still(v(-128, -128, 0)),
            still(v(128, -128, 0)),
            still(v(-128, 128, 0)),
        );
        assert_eq!(vertex_face(p, a, b, c, &pr), Ccd::StartsInside);
    }

    /// Oracle 5: translation and the order of the two edges do not change the answer.
    #[test]
    fn translation_and_pair_order_do_not_change_the_answer() {
        let pr = params(Fix128::ZERO);
        let (a, b) = (
            [v(-64, 0, 64), v(-64, 0, -64)],
            [v(64, 0, 64), v(64, 0, -64)],
        );
        let (c, d) = (still(v(0, -64, 0)), still(v(0, 64, 0)));
        let base = edge_edge(a, b, c, d, &pr);
        assert!(matches!(base, Ccd::Hit { .. }), "{base:?}");
        let s = v(192, -320, 448);
        let sh = |x: [Vec3Fix; 2]| [x[0] + s, x[1] + s];
        assert_eq!(edge_edge(sh(a), sh(b), sh(c), sh(d), &pr), base);
        assert_eq!(edge_edge(c, d, a, b, &pr), base);
    }

    /// Oracle 7: degenerate inputs.
    #[test]
    fn degenerate_pairs_decide_as_their_geometry_says() {
        let pr = params(q(1, 4));
        let (a, b, c) = (
            still(v(-128, -128, 0)),
            still(v(128, -128, 0)),
            still(v(-128, 128, 0)),
        );
        assert_eq!(
            vertex_face(still(v(-32, -32, 8)), a, b, c, &pr),
            Ccd::StartsInside,
            "static inside"
        );
        assert_eq!(
            vertex_face(still(v(-32, -32, 64)), a, b, c, &pr),
            Ccd::Clear,
            "static outside"
        );
        let z = params(Fix128::ZERO);
        // through the edge (y = -2 is the edge from a to b) at t = 1/2
        let r = vertex_face([v(0, -128, 64), v(0, -128, -64)], a, b, c, &z);
        assert!(matches!(r, Ccd::Hit { .. }) && t_of(r) <= q(1, 2), "{r:?}");
        // in the plane, sliding in through the edge x = -2 at t = 1/2
        let r = vertex_face([v(-192, 0, 0), v(-64, 0, 0)], a, b, c, &z);
        assert!(
            matches!(r, Ccd::Hit { .. } | Ccd::Capped { .. }) && t_of(r) <= q(1, 2),
            "{r:?}"
        );
    }

    /// Oracle 8 (0d item 19): a tiny budget caps with a conservative start time.
    #[test]
    fn a_small_budget_caps_conservatively() {
        let mut pr = params(Fix128::ZERO);
        pr.max_boxes = 8;
        let (a, b, c) = (
            still(v(-128, -128, 0)),
            still(v(128, -128, 0)),
            still(v(-128, 128, 0)),
        );
        let r = vertex_face([v(-32, -32, 64), v(-32, -32, -64)], a, b, c, &pr);
        assert!(
            matches!(r, Ccd::Capped { .. }) && t_of(r) <= q(1, 2),
            "{r:?}"
        );
    }

    /// Oracle 11 (0d item 20): at the depth bound a corner value is exact for the largest
    /// raw magnitudes the bound assumes, and a split past it is refused.
    #[test]
    fn corner_values_are_exact_at_the_depth_bound() {
        assert!(split_allowed(MAX_DEPTH_SUM));
        assert!(!split_allowed(MAX_DEPTH_SUM + 1));
        let m = Fix128::from_raw(1 << 62, 0);
        let pts: Moving = [
            [m, (Fix128::ZERO - m)],
            [(Fix128::ZERO - m), m],
            [(Fix128::ZERO - m), m],
            [(Fix128::ZERO - m), m],
        ]
        .map(|[x, y]| [Vec3Fix::new(x, x, x), Vec3Fix::new(y, y, y)]);
        let (mt, muv) = (MAX_T_DEPTH, MAX_DEPTH_SUM - MAX_T_DEPTH);
        let z = Wide::from_u128(0);
        for kind in [Kind::VertexFace, Kind::EdgeEdge] {
            let c = corner(
                kind,
                &pts,
                0,
                &CornerAt {
                    kt: 0,
                    mt,
                    ku: &z,
                    kv: &z,
                    muv,
                },
            )
            .expect("fits at the bound");
            // t = 0, u = v = 0: F = p0 − a0 (vertex-face) or a0 − c0 (edge-edge), both 2m
            let want = Wide::diff(m, Fix128::ZERO - m).shl(mt + muv).expect("fits");
            assert_eq!(c.cmp_value(&want), core::cmp::Ordering::Equal);
        }
    }

    /// Oracles 6 and 10: over a seeded ensemble, every pair the independent sampled distance
    /// finds within delta is found, never later, and every reported hit is within
    /// √3 (delta + eps_b) of contact (plus the sampling slack).
    #[test]
    fn the_ensemble_has_no_false_negative_and_a_bounded_error_side() {
        let pr = params(q(1, 8));
        let (delta, eps) = (pr.delta.to_f64(), pr.eps_b.to_f64());
        let mut seed: u64 = 0x9e37_79b9_7f4a_7c15;
        let mut rnd = || {
            seed = seed
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            ((seed >> 33) % 129) as i64 - 64 // [-1, 1] in steps of 1/64
        };
        let (mut hits, mut clear, mut inside) = (0, 0, 0);
        let mut max_popped = 0usize;
        const N: usize = 1 << 10;
        for i in 0..240 {
            let kind = if i % 2 == 0 {
                Kind::VertexFace
            } else {
                Kind::EdgeEdge
            };
            let pts: Moving =
                core::array::from_fn(|_| [v(rnd(), rnd(), rnd()), v(rnd(), rnd(), rnd())]);
            let (r, popped) = run_counted(kind, pts, &pr);
            max_popped = max_popped.max(popped);
            let speed = pts
                .iter()
                .map(|m| dot(sub(f(m[1]), f(m[0])), sub(f(m[1]), f(m[0]))).sqrt())
                .fold(0.0, f64::max);
            let slack = 2.0 * speed / N as f64;
            let ds: Vec<f64> = (0..=N)
                .map(|k| dist(kind, &pts, k as f64 / N as f64))
                .collect();
            let first_in = ds.iter().position(|&d| d <= delta * (1.0 - 1e-9));
            let min_d = ds.iter().copied().fold(f64::INFINITY, f64::min);
            match r {
                Ccd::StartsInside => inside += 1,
                Ccd::Clear => {
                    clear += 1;
                    assert!(
                        first_in.is_none(),
                        "pair {i}: reference within delta at sample {first_in:?}, CCD clear"
                    );
                }
                Ccd::Hit { t_lo } | Ccd::Capped { t_lo } => {
                    hits += 1;
                    if let Some(k) = first_in {
                        assert!(
                            t_lo.to_f64() <= k as f64 / N as f64 + 1e-12,
                            "pair {i}: t_lo {} after the reference {}",
                            t_lo.to_f64(),
                            k as f64 / N as f64
                        );
                    }
                    if matches!(r, Ccd::Hit { .. }) {
                        assert!(
                            min_d <= 3f64.sqrt() * (delta + eps) + slack,
                            "pair {i}: reported hit, reference minimum {min_d}"
                        );
                    }
                }
            }
            if first_in == Some(0) {
                assert_eq!(r, Ccd::StartsInside, "pair {i}: Euclidean inside at t = 0");
            }
        }
        std::eprintln!("ccd ensemble max boxes popped: {max_popped}");
        assert!(
            hits > 10 && clear > 10,
            "ensemble too one-sided: hits {hits}, clear {clear}, inside {inside}"
        );
    }
}
