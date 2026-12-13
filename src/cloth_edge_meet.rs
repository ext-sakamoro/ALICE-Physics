//! Whether two edges whose endpoints move linearly over a frame meet, and whether a moving
//! vertex passes through a moving triangle, decided exactly: the frame events of the crossings
//! counter (edge pairs and vertex–face pairs). It shares no predicate with the
//! repair (`edge_pair_frame_contact`, `segment_pierces_triangle`) or with the continuous test
//! (`ccd`): those decide "came within a thickness", this decides "shared a point".
//!
//! # MODEL
//!
//! **Equations.** Over the frame `t ∈ [0, 1]` every endpoint moves on a line,
//! `a(t) = a₀ + t (a₁ − a₀)` and likewise `b`, `c`, `d`; the edges are `ab` and `cd`. The four
//! points are coplanar where the cubic `f(t) = det[b − a, c − a, d − a]` vanishes. At a
//! coplanar instant `t*` the segments share a point when, with `n = (b − a) × (d − c)`:
//!
//! - `n(t*) ≠ 0`: drop an axis `k` with `n_k(t*) ≠ 0` (the projected lines then cross) and
//!   require `o(a,b,c) · o(a,b,d) ≤ 0` and `o(c,d,a) · o(c,d,b) ≤ 0` for the 2D orientation
//!   `o` in the remaining axes (closed: a vertex on the other edge meets);
//! - `n(t*) = 0` with both edges of non-zero length: the edges are parallel; they meet when
//!   they are collinear and their extents along an axis where they are not degenerate
//!   overlap (closed);
//! - an edge of zero length at `t*` is not a segment and has **no** edge meeting there (a
//!   whole cloth collapsing to one point meets nowhere); the instant is reported apart
//!   ([`PairMeet::zero_length`]) and never counted.
//!
//! The frame is the half-open interval `(0, 1]`: a root at `t = 1` belongs to this frame, a
//! root at `t = 0` to the previous one. The pair is a frame **event** when the sum of the
//! multiplicities of the meeting instants in `(0, 1]` is odd: one pass counts, a pass and back
//! counts 0, a graze (a double root) counts 0. `f ≡ 0` (coplanar for the whole frame) is
//! reported apart and is never an event.
//!
//! A vertex–face pair `(p; a, b, c)`, all four points moving linearly over the frame (the
//! vertex–face continuous test of Provot 1997 and Bridson et al. 2002), is coplanar where the
//! cubic `f(t) = det[b − a, c − a, p − a]` vanishes. At a coplanar instant `t*`, with
//! `n = (b − a) × (c − a)`:
//!
//! - `n(t*) ≠ 0`: drop an axis `k` with `n_k(t*) ≠ 0` and require the 2D orientations
//!   `o(a,b,p)`, `o(b,c,p)`, `o(c,a,p)` in the remaining axes to have no two opposite strict
//!   signs (closed: a vertex on an edge or a corner of the triangle passes);
//! - `n(t*) = 0`: the triangle has zero area there; the instant is reported apart
//!   ([`FaceMeet::zero_area`]) and never counted.
//!
//! The frame rule, the event rule (odd sum of multiplicities in `(0, 1]`) and `f ≡ 0` reported
//! apart are the same as for edge pairs.
//!
//! Exactness: every quantity is a polynomial in `t` with integer coefficients (the raw
//! `Fix128` values; a common scale changes no sign), evaluated as an exact sign:
//!
//! - multiple roots: `f` has degree ≤ 3, so a multiple root is rational and the
//!   discriminant decides whether there is one; the double and simple roots of a cubic with
//!   `Δ = 0` are `r = (9ad − bc) / (2(b² − 3ac))`, `s = (4abc − 9a²d − b³) / (a(b² − 3ac))`,
//!   and a triple root `−b / 3a` when also `b² = 3ac` (the square-free split of the
//!   ruling's Yun step, in closed form for degree 3);
//! - simple roots: isolated on `(0, 1)` by subdivision at dyadic points with the Bernstein
//!   coefficients' sign variations (0: no root, 1: exactly one), `t = 1` tested directly;
//! - the sign of a polynomial `g` at an isolated root: `g` vanishes there exactly when the
//!   root is a root of `gcd(f, g)` (pseudo-remainder sequence), detected by the variation
//!   count of the gcd on the interval; otherwise the interval is refined until all of `g`'s
//!   Bernstein coefficients on it have one strict sign.
//!
//! **Units.** Positions in m (raw `Fix128`); `t` is the frame fraction; all decisions are
//! signs, without units.
//!
//! **Conservation.** None: this classifies a pair and moves nothing.
//!
//! **Valid range.** Any `Fix128` positions. The integers grow with the subdivision depth;
//! past [`MAX_BITS`] bits or [`MAX_DEPTH`] halvings the call returns
//! [`EdgeMeetError::WidthExceeded`] instead of deciding.
//!
//! **Approximations.** None: every decision is the exact sign of an integer expression.
//!
//! **Verification.** `every_row_of_the_exact_reference_corpus_gets_the_reference_decision`
//! (this file) against the exact rational reference
//! corpus `tests/fixtures/cloth_edge_pair_events.txt` (written by
//! `scripts/gen_edge_pair_event_corpus.py`, which decides each row with exact algebraic
//! roots and a 3D formulation that shares nothing with this file);
//! `every_row_of_the_vertex_face_corpus_gets_the_reference_decision` (in `cloth.rs`) against
//! `tests/fixtures/cloth_vertex_face_events.txt` (2551 rows, written by
//! `scripts/gen_vertex_face_event_corpus.py` with exact roots and a 3D inside test over the
//! triangle's normal); through the counter, `a_triangle_sweeping_over_a_still_vertex_is_one_crossing`,
//! `two_edges_passing_beside_within_the_thickness_are_no_crossing` and
//! `a_whole_sheet_collapsing_to_one_point_is_no_crossing`.
//!
//! **Tiers.** L0 only: one exact decision, no lighter tier.

use crate::math::{Fix128, Vec3Fix};
#[cfg(not(feature = "std"))]
use alloc::vec;
#[cfg(not(feature = "std"))]
use alloc::vec::Vec;
use core::cmp::Ordering;

/// The widest integer, in bits, a decision may build. Derivation: the cubic's coefficients
/// need at most 396 bits (raw differences of 130 bits, six signed triple products, three
/// binomial terms); one halving adds at most 3 bits to a degree-3 Bernstein form, and the
/// separation of two roots of such a cubic is above `2^-1250`, so no isolation needs more
/// than [`MAX_DEPTH`] halvings: `396 + 3 * 1300 + 56 = 4352`.
pub(crate) const MAX_BITS: usize = 4352;
/// The deepest interval halving a decision may take (see [`MAX_BITS`]).
pub(crate) const MAX_DEPTH: u32 = 1300;

/// Why a pair was not decided.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum EdgeMeetError {
    /// The exact integers or the halving depth went past the derived bound.
    WidthExceeded,
}

/// The decision for one edge pair over a frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum EdgeMeet {
    /// The pair meets at an odd number of instants (with multiplicity) in `(0, 1]`.
    Event,
    /// It does not, or an even number of times.
    NoEvent,
    /// The four points are coplanar for the whole frame (`f ≡ 0`); never an event.
    Coplanar,
}

/// [`edge_pair_meet`]'s decision, and whether an edge had zero length at a coplanar
/// instant in `(0, 1]` (that instant is not a meeting).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct PairMeet {
    /// The decision.
    pub(crate) meet: EdgeMeet,
    /// An edge was a point at some coplanar instant of the frame.
    pub(crate) zero_length: bool,
}

/// The largest integer width and halving depth a run used, for the corpus report.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Meter {
    /// Bits of the widest integer built.
    pub(crate) max_bits: usize,
    /// Deepest halving.
    pub(crate) max_depth: u32,
}

impl Meter {
    fn note(&mut self, p: &[Int]) -> Result<(), EdgeMeetError> {
        for c in p {
            self.max_bits = self.max_bits.max(c.bits());
        }
        if self.max_bits > MAX_BITS {
            return Err(EdgeMeetError::WidthExceeded);
        }
        Ok(())
    }

    fn depth(&mut self, k: u32) -> Result<(), EdgeMeetError> {
        self.max_depth = self.max_depth.max(k);
        if k > MAX_DEPTH {
            return Err(EdgeMeetError::WidthExceeded);
        }
        Ok(())
    }
}

// ---- integers ---------------------------------------------------------------------------

/// A signed integer of any width: sign and little-endian magnitude without high zero limbs
/// (zero is the empty magnitude, never negative).
#[derive(Clone, Debug, PartialEq, Eq)]
struct Int {
    neg: bool,
    mag: Vec<u64>,
}

impl Int {
    fn zero() -> Self {
        Self {
            neg: false,
            mag: Vec::new(),
        }
    }

    fn small(v: i64) -> Self {
        Self::from_i128(i128::from(v))
    }

    fn from_i128(v: i128) -> Self {
        let m = v.unsigned_abs();
        Self {
            neg: v < 0,
            mag: vec![m as u64, (m >> 64) as u64],
        }
        .trim()
    }

    fn raw(f: Fix128) -> Self {
        Self::from_i128((i128::from(f.hi) << 64) | i128::from(f.lo))
    }

    fn trim(mut self) -> Self {
        while self.mag.last() == Some(&0) {
            self.mag.pop();
        }
        if self.mag.is_empty() {
            self.neg = false;
        }
        self
    }

    fn is_zero(&self) -> bool {
        self.mag.is_empty()
    }

    fn sign(&self) -> i8 {
        if self.mag.is_empty() {
            0
        } else if self.neg {
            -1
        } else {
            1
        }
    }

    fn bits(&self) -> usize {
        match self.mag.last() {
            None => 0,
            Some(&top) => 64 * (self.mag.len() - 1) + (64 - top.leading_zeros() as usize),
        }
    }

    fn cmp_mag(a: &[u64], b: &[u64]) -> Ordering {
        if a.len() != b.len() {
            return a.len().cmp(&b.len());
        }
        for k in (0..a.len()).rev() {
            match a[k].cmp(&b[k]) {
                Ordering::Equal => {}
                o => return o,
            }
        }
        Ordering::Equal
    }

    fn add_mag(a: &[u64], b: &[u64]) -> Vec<u64> {
        let n = a.len().max(b.len());
        let mut out = Vec::with_capacity(n + 1);
        let mut carry = 0u128;
        for k in 0..n {
            let s =
                u128::from(*a.get(k).unwrap_or(&0)) + u128::from(*b.get(k).unwrap_or(&0)) + carry;
            out.push(s as u64);
            carry = s >> 64;
        }
        out.push(carry as u64);
        out
    }

    /// `a - b` for `|a| >= |b|`.
    fn sub_mag(a: &[u64], b: &[u64]) -> Vec<u64> {
        let mut out = Vec::with_capacity(a.len());
        let mut borrow = 0u64;
        for (k, &x) in a.iter().enumerate() {
            let (d1, o1) = x.overflowing_sub(*b.get(k).unwrap_or(&0));
            let (d2, o2) = d1.overflowing_sub(borrow);
            out.push(d2);
            borrow = u64::from(o1 || o2);
        }
        out
    }

    fn add(&self, o: &Self) -> Self {
        if self.neg == o.neg {
            return Self {
                neg: self.neg,
                mag: Self::add_mag(&self.mag, &o.mag),
            }
            .trim();
        }
        match Self::cmp_mag(&self.mag, &o.mag) {
            Ordering::Equal => Self::zero(),
            Ordering::Greater => Self {
                neg: self.neg,
                mag: Self::sub_mag(&self.mag, &o.mag),
            }
            .trim(),
            Ordering::Less => Self {
                neg: o.neg,
                mag: Self::sub_mag(&o.mag, &self.mag),
            }
            .trim(),
        }
    }

    fn neg(&self) -> Self {
        Self {
            neg: !self.neg && !self.mag.is_empty(),
            mag: self.mag.clone(),
        }
    }

    fn sub(&self, o: &Self) -> Self {
        self.add(&o.neg())
    }

    fn mul(&self, o: &Self) -> Self {
        if self.is_zero() || o.is_zero() {
            return Self::zero();
        }
        let mut out = vec![0u64; self.mag.len() + o.mag.len()];
        for (i, &x) in self.mag.iter().enumerate() {
            let mut carry = 0u128;
            for (j, &y) in o.mag.iter().enumerate() {
                let cur = u128::from(out[i + j]) + u128::from(x) * u128::from(y) + carry;
                out[i + j] = cur as u64;
                carry = cur >> 64;
            }
            let mut k = i + o.mag.len();
            while carry != 0 {
                let cur = u128::from(out[k]) + carry;
                out[k] = cur as u64;
                carry = cur >> 64;
                k += 1;
            }
        }
        Self {
            neg: self.neg != o.neg,
            mag: out,
        }
        .trim()
    }

    fn shl(&self, n: u32) -> Self {
        if self.is_zero() {
            return Self::zero();
        }
        let (limbs, bits) = ((n / 64) as usize, n % 64);
        let mut out = vec![0u64; limbs];
        let mut carry = 0u64;
        for &x in &self.mag {
            if bits == 0 {
                out.push(x);
            } else {
                out.push((x << bits) | carry);
                carry = x >> (64 - bits);
            }
        }
        out.push(carry);
        Self {
            neg: self.neg,
            mag: out,
        }
        .trim()
    }
}

// ---- polynomials (coefficients from t^0 up, no high zeros) ------------------------------

type Poly = Vec<Int>;

fn ptrim(mut p: Poly) -> Poly {
    while p.last().is_some_and(Int::is_zero) {
        p.pop();
    }
    p
}

fn padd(a: &[Int], b: &[Int]) -> Poly {
    let n = a.len().max(b.len());
    let z = Int::zero();
    ptrim(
        (0..n)
            .map(|k| a.get(k).unwrap_or(&z).add(b.get(k).unwrap_or(&z)))
            .collect(),
    )
}

fn psub(a: &[Int], b: &[Int]) -> Poly {
    let n = a.len().max(b.len());
    let z = Int::zero();
    ptrim(
        (0..n)
            .map(|k| a.get(k).unwrap_or(&z).sub(b.get(k).unwrap_or(&z)))
            .collect(),
    )
}

fn pmul(a: &[Int], b: &[Int]) -> Poly {
    if a.is_empty() || b.is_empty() {
        return Vec::new();
    }
    let mut out = vec![Int::zero(); a.len() + b.len() - 1];
    for (i, x) in a.iter().enumerate() {
        for (j, y) in b.iter().enumerate() {
            out[i + j] = out[i + j].add(&x.mul(y));
        }
    }
    ptrim(out)
}

fn pscale(a: &[Int], s: &Int) -> Poly {
    ptrim(a.iter().map(|x| x.mul(s)).collect())
}

/// `p(n / d) · d^deg` for `d > 0`: same sign as `p(n / d)`.
fn eval_rat(p: &[Int], n: &Int, d: &Int) -> Int {
    let deg = p.len().saturating_sub(1);
    let mut acc = Int::zero();
    let mut npow = Int::small(1);
    let mut dpows = vec![Int::small(1); deg + 1];
    for k in 1..=deg {
        dpows[k] = dpows[k - 1].mul(d);
    }
    for (i, c) in p.iter().enumerate() {
        acc = acc.add(&c.mul(&npow).mul(&dpows[deg - i]));
        npow = npow.mul(n);
    }
    acc
}

/// The pseudo-remainder of `a` by `b` (`b` non-zero): `lc(b)^k a − q b`, degree below `b`'s.
fn prem(a: &[Int], b: &[Int]) -> Poly {
    let mut r: Poly = a.to_vec();
    let db = b.len() - 1;
    let lb = &b[db];
    while r.len() > db && !r.is_empty() {
        let dr = r.len() - 1;
        let lr = r[dr].clone();
        let mut shifted = vec![Int::zero(); dr - db];
        shifted.extend(b.iter().map(|x| x.mul(&lr)));
        r = psub(&pscale(&r, lb), &shifted);
    }
    r
}

/// A greatest common divisor up to a constant factor (pseudo-remainder sequence).
fn pgcd(a: &[Int], b: &[Int], meter: &mut Meter) -> Result<Poly, EdgeMeetError> {
    let (mut x, mut y) = (ptrim(a.to_vec()), ptrim(b.to_vec()));
    if x.len() < y.len() {
        core::mem::swap(&mut x, &mut y);
    }
    while !y.is_empty() {
        let r = prem(&x, &y);
        meter.note(&r)?;
        x = y;
        y = r;
    }
    Ok(x)
}

/// `2^(k·deg) · p(lo + (hi − lo) u)` as a polynomial in `u`, for `lo = p0 / 2^k`,
/// `hi = q0 / 2^k`.
fn on_interval(p: &[Int], p0: &Int, q0: &Int, k: u32) -> Poly {
    let deg = p.len().saturating_sub(1);
    let line: Poly = ptrim(vec![p0.clone(), q0.sub(p0)]);
    let mut out: Poly = Vec::new();
    let mut lpow: Poly = vec![Int::small(1)];
    for (i, c) in p.iter().enumerate() {
        let scale = c.shl(k * (deg - i) as u32);
        out = padd(&out, &pscale(&lpow, &scale));
        lpow = pmul(&lpow, &line);
    }
    out
}

/// Bernstein coefficients on `[0, 1]` of a polynomial of degree `n ≤ 3` (as the declared
/// degree `n`), each multiplied by the same positive constant.
fn bernstein(h: &[Int], n: usize) -> Vec<Int> {
    // b_j = Σ_{i ≤ j} C(j, i) / C(n, i) h_i, times lcm of C(n, ·) (1, 1, 2, 3 for n = 0..3)
    const BIN: [[i64; 4]; 4] = [[1, 0, 0, 0], [1, 1, 0, 0], [1, 2, 1, 0], [1, 3, 3, 1]];
    let lcm = [1i64, 1, 2, 3][n];
    let z = Int::zero();
    (0..=n)
        .map(|j| {
            let mut acc = Int::zero();
            for (i, (&bj, &bn)) in BIN[j].iter().zip(BIN[n].iter()).enumerate().take(j + 1) {
                let w = bj * (lcm / bn);
                acc = acc.add(&h.get(i).unwrap_or(&z).mul(&Int::small(w)));
            }
            acc
        })
        .collect()
}

fn variations(b: &[Int]) -> usize {
    let mut last = 0i8;
    let mut v = 0;
    for c in b {
        let s = c.sign();
        if s != 0 {
            if last != 0 && s != last {
                v += 1;
            }
            last = s;
        }
    }
    v
}

/// A root of `f` in `(0, 1]`: exact rational `n / d` (`d > 0`), or the only root of a
/// square-free `f` in the open dyadic interval `(p / 2^k, q / 2^k)`.
#[derive(Clone, Debug)]
enum Root {
    Rat(Int, Int),
    Iso { p: Int, q: Int, k: u32 },
}

/// Sign variations of `g`'s Bernstein coefficients on `(p / 2^k, q / 2^k)`, and whether all
/// of them have one strict sign (then that sign).
fn bern_on(
    g: &[Int],
    p: &Int,
    q: &Int,
    k: u32,
    meter: &mut Meter,
) -> Result<(usize, Option<i8>), EdgeMeetError> {
    let n = g.len().saturating_sub(1);
    let h = on_interval(g, p, q, k);
    let b = bernstein(&h, n);
    meter.note(&b)?;
    let s0 = b.first().map_or(0, Int::sign);
    let uniform = (s0 != 0 && b.iter().all(|c| c.sign() == s0)).then_some(s0);
    Ok((variations(&b), uniform))
}

/// Halve an isolating interval of the square-free `f`, keeping the half with the root (or
/// returning the midpoint when it is the root).
fn refine(f: &[Int], root: &mut Root, meter: &mut Meter) -> Result<(), EdgeMeetError> {
    let Root::Iso { p, q, k } = root else {
        return Ok(());
    };
    let (p2, q2, m) = (p.shl(1), q.shl(1), p.add(q));
    let k2 = *k + 1;
    meter.depth(k2)?;
    if eval_rat(f, &m, &Int::small(1).shl(k2)).is_zero() {
        *root = Root::Rat(m, Int::small(1).shl(k2));
        return Ok(());
    }
    let (v, _) = bern_on(f, &p2, &m, k2, meter)?;
    *root = if v == 1 {
        Root::Iso { p: p2, q: m, k: k2 }
    } else {
        Root::Iso { p: m, q: q2, k: k2 }
    };
    Ok(())
}

/// The sign of `g` at the root of `f` (square-free when the root is isolated).
fn sign_at(f: &[Int], g: &[Int], root: &mut Root, meter: &mut Meter) -> Result<i8, EdgeMeetError> {
    if g.is_empty() {
        return Ok(0);
    }
    if let Root::Rat(n, d) = root {
        return Ok(eval_rat(g, n, d).sign());
    }
    // exact zero: the root is a root of gcd(f, g); the gcd's roots are simple roots of f, and
    // the interval holds exactly one root of f
    let h = pgcd(f, g, meter)?;
    if h.len() > 1 {
        loop {
            let (p, q, k) = match &*root {
                Root::Rat(n, d) => return Ok(eval_rat(g, n, d).sign()),
                Root::Iso { p, q, k } => (p, q, k),
            };
            let (v, _) = bern_on(&h, p, q, *k, meter)?;
            if v == 0 {
                break;
            }
            if v == 1 {
                return Ok(0);
            }
            refine(f, root, meter)?;
        }
    }
    loop {
        let (p, q, k) = match &*root {
            Root::Rat(n, d) => return Ok(eval_rat(g, n, d).sign()),
            Root::Iso { p, q, k } => (p, q, k),
        };
        if let (_, Some(s)) = bern_on(g, p, q, *k, meter)? {
            return Ok(s);
        }
        refine(f, root, meter)?;
    }
}

/// `n / d` with a positive denominator.
fn rat(n: Int, d: Int) -> Root {
    if d.sign() < 0 {
        Root::Rat(n.neg(), d.neg())
    } else {
        Root::Rat(n, d)
    }
}

/// The roots of `f` in `(0, 1]` with their multiplicities. `f` is non-zero, degree ≤ 3.
fn frame_roots(f: &[Int], meter: &mut Meter) -> Result<(Vec<(Root, u32)>, bool), EdgeMeetError> {
    let z = Int::zero();
    let c = |i: usize| f.get(i).unwrap_or(&z).clone();
    let in_frame = |n: &Int, d: &Int| -> bool {
        // d may be negative: normalise
        let (n, d) = if d.sign() < 0 {
            (n.neg(), d.neg())
        } else {
            (n.clone(), d.clone())
        };
        n.sign() > 0 && n.sub(&d).sign() <= 0
    };
    let deg = f.len() - 1;
    let mut out = Vec::new();
    // multiple roots (rational) from the discriminant
    let disc = match deg {
        2 => c(1).mul(&c(1)).sub(&Int::small(4).mul(&c(2)).mul(&c(0))),
        3 => {
            let (a, b, cc, d) = (c(3), c(2), c(1), c(0));
            Int::small(18)
                .mul(&a)
                .mul(&b)
                .mul(&cc)
                .mul(&d)
                .sub(&Int::small(4).mul(&b).mul(&b).mul(&b).mul(&d))
                .add(&b.mul(&b).mul(&cc).mul(&cc))
                .sub(&Int::small(4).mul(&a).mul(&cc).mul(&cc).mul(&cc))
                .sub(&Int::small(27).mul(&a).mul(&a).mul(&d).mul(&d))
        }
        _ => Int::small(1),
    };
    if deg == 1 {
        let (n, d) = (c(0).neg(), c(1));
        if in_frame(&n, &d) {
            out.push((rat(n, d), 1));
        }
        return Ok((out, true));
    }
    if disc.is_zero() {
        if deg == 2 {
            let (n, d) = (c(1).neg(), Int::small(2).mul(&c(2)));
            if in_frame(&n, &d) {
                out.push((rat(n, d), 2));
            }
            return Ok((out, true));
        }
        let (a, b, cc, d) = (c(3), c(2), c(1), c(0));
        let q = b.mul(&b).sub(&Int::small(3).mul(&a).mul(&cc));
        if q.is_zero() {
            let (n, dd) = (b.neg(), Int::small(3).mul(&a));
            if in_frame(&n, &dd) {
                out.push((rat(n, dd), 3));
            }
            return Ok((out, true));
        }
        let (rn, rd) = (
            Int::small(9).mul(&a).mul(&d).sub(&b.mul(&cc)),
            Int::small(2).mul(&q),
        );
        let (sn, sd) = (
            Int::small(4)
                .mul(&a)
                .mul(&b)
                .mul(&cc)
                .sub(&Int::small(9).mul(&a).mul(&a).mul(&d))
                .sub(&b.mul(&b).mul(&b)),
            a.mul(&q),
        );
        if in_frame(&rn, &rd) {
            out.push((rat(rn, rd), 2));
        }
        if in_frame(&sn, &sd) {
            out.push((rat(sn, sd), 1));
        }
        return Ok((out, true));
    }
    // square-free: t = 1 directly, then isolate in (0, 1)
    let one = Int::small(1);
    if eval_rat(f, &one, &one).is_zero() {
        out.push((Root::Rat(one.clone(), one.clone()), 1));
    }
    let mut stack = vec![(Int::zero(), Int::small(1), 0u32)];
    while let Some((p, q, k)) = stack.pop() {
        meter.depth(k)?;
        let (v, _) = bern_on(f, &p, &q, k, meter)?;
        if v == 0 {
            continue;
        }
        if v == 1 {
            out.push((Root::Iso { p, q, k }, 1));
            continue;
        }
        let k2 = k + 1;
        let m = p.add(&q);
        let den = Int::small(1).shl(k2);
        if eval_rat(f, &m, &den).is_zero() {
            out.push((Root::Rat(m.clone(), den), 1));
        }
        stack.push((p.shl(1), m.clone(), k2));
        stack.push((m, q.shl(1), k2));
    }
    Ok((out, false))
}

type PVec = [Poly; 3];

fn lin(p0: Vec3Fix, p1: Vec3Fix) -> PVec {
    let one = |a: Fix128, b: Fix128| ptrim(vec![Int::raw(a), Int::raw(b).sub(&Int::raw(a))]);
    [one(p0.x, p1.x), one(p0.y, p1.y), one(p0.z, p1.z)]
}

fn vsub(a: &PVec, b: &PVec) -> PVec {
    [psub(&a[0], &b[0]), psub(&a[1], &b[1]), psub(&a[2], &b[2])]
}

fn vcross(a: &PVec, b: &PVec) -> PVec {
    [
        psub(&pmul(&a[1], &b[2]), &pmul(&a[2], &b[1])),
        psub(&pmul(&a[2], &b[0]), &pmul(&a[0], &b[2])),
        psub(&pmul(&a[0], &b[1]), &pmul(&a[1], &b[0])),
    ]
}

fn vdot(a: &PVec, b: &PVec) -> Poly {
    padd(
        &padd(&pmul(&a[0], &b[0]), &pmul(&a[1], &b[1])),
        &pmul(&a[2], &b[2]),
    )
}

/// What two edges do at one coplanar instant.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Met {
    /// The segments share a point.
    Yes,
    /// They do not.
    No,
    /// An edge has zero length at the instant: it is not a segment, so there is no edge
    /// meeting (the instant is reported, not counted).
    ZeroLength,
}

/// Whether segments `ab` and `cd` share a point at the root (where they are coplanar).
fn meet_at(
    f: &[Int],
    root: &mut Root,
    [a, b, c, d]: &[PVec; 4],
    meter: &mut Meter,
) -> Result<Met, EdgeMeetError> {
    let (e, w) = (vsub(b, a), vsub(d, c));
    let n = vcross(&e, &w);
    let mut s = |g: &Poly, root: &mut Root| sign_at(f, g, root, meter);
    let yes = |m: bool| if m { Met::Yes } else { Met::No };
    for (k, nk) in n.iter().enumerate() {
        if s(nk, root)? != 0 {
            let (i, j) = ((k + 1) % 3, (k + 2) % 3);
            let o = |p: &PVec, q: &PVec, r: &PVec| {
                let (u, v) = (vsub(q, p), vsub(r, p));
                psub(&pmul(&u[i], &v[j]), &pmul(&u[j], &v[i]))
            };
            let s1 = s(&o(a, b, c), root)?;
            let s2 = s(&o(a, b, d), root)?;
            if s1 * s2 > 0 {
                return Ok(Met::No);
            }
            let s3 = s(&o(c, d, a), root)?;
            let s4 = s(&o(c, d, b), root)?;
            return Ok(yes(s3 * s4 <= 0));
        }
    }
    // n = 0 at the root: an edge of zero length, or two parallel edges
    let mut zero = |v: &PVec, root: &mut Root| -> Result<bool, EdgeMeetError> {
        for x in v {
            if s(x, root)? != 0 {
                return Ok(false);
            }
        }
        Ok(true)
    };
    if zero(&e, root)? || zero(&w, root)? {
        return Ok(Met::ZeroLength);
    }
    if !zero(&vcross(&e, &vsub(c, a)), root)? {
        return Ok(Met::No); // parallel, not on one line
    }
    // collinear: the extents along an axis where `ab` is not degenerate overlap (closed)
    let mut axis = 0;
    for (k, ek) in e.iter().enumerate() {
        if s(ek, root)? != 0 {
            axis = k;
            break;
        }
    }
    let mut le = |p: &PVec, q: &PVec, root: &mut Root| -> Result<bool, EdgeMeetError> {
        Ok(s(&psub(&p[axis], &q[axis]), root)? <= 0)
    };
    let (l1, h1) = if le(a, b, root)? { (a, b) } else { (b, a) };
    let (l2, h2) = if le(c, d, root)? { (c, d) } else { (d, c) };
    Ok(yes(le(l1, h2, root)? && le(l2, h1, root)?))
}

/// The decision for edges `a → b` and `c → d`, each endpoint given as `(start, end)`.
pub(crate) fn edge_pair_meet(
    a: (Vec3Fix, Vec3Fix),
    b: (Vec3Fix, Vec3Fix),
    c: (Vec3Fix, Vec3Fix),
    d: (Vec3Fix, Vec3Fix),
    meter: &mut Meter,
) -> Result<PairMeet, EdgeMeetError> {
    let pts = [lin(a.0, a.1), lin(b.0, b.1), lin(c.0, c.1), lin(d.0, d.1)];
    let (ba, ca, da) = (
        vsub(&pts[1], &pts[0]),
        vsub(&pts[2], &pts[0]),
        vsub(&pts[3], &pts[0]),
    );
    let f = vdot(&ba, &vcross(&ca, &da));
    meter.note(&f)?;
    if f.is_empty() {
        return Ok(PairMeet {
            meet: EdgeMeet::Coplanar,
            zero_length: false,
        });
    }
    let (roots, _) = frame_roots(&f, meter)?;
    let (mut total, mut zero_length) = (0u32, false);
    for (mut root, m) in roots {
        match meet_at(&f, &mut root, &pts, meter)? {
            Met::Yes => total += m,
            Met::No => {}
            Met::ZeroLength => zero_length = true,
        }
    }
    Ok(PairMeet {
        meet: if total % 2 == 1 {
            EdgeMeet::Event
        } else {
            EdgeMeet::NoEvent
        },
        zero_length,
    })
}

/// [`vertex_face_meet`]'s decision, and whether the triangle had zero area at a coplanar
/// instant in `(0, 1]` (that instant is not a meeting: the triangle has no plane there).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct FaceMeet {
    /// The decision.
    pub(crate) meet: EdgeMeet,
    /// The triangle was degenerate (zero area) at some coplanar instant of the frame.
    pub(crate) zero_area: bool,
}

/// Whether `p` lies in the closed triangle `abc` at the root (where the four are coplanar):
/// with `n = (b − a) × (c − a)`, on an axis `k` with `n_k(t*) ≠ 0`, the three 2D orientations
/// `o(a, b, p)`, `o(b, c, p)`, `o(c, a, p)` in the other two axes are all ≥ 0 or all ≤ 0.
/// `n(t*) = 0` is a zero-area triangle.
fn inside_at(
    f: &[Int],
    root: &mut Root,
    [p, a, b, c]: &[PVec; 4],
    meter: &mut Meter,
) -> Result<Met, EdgeMeetError> {
    let n = vcross(&vsub(b, a), &vsub(c, a));
    let mut s = |g: &Poly, root: &mut Root| sign_at(f, g, root, meter);
    for (k, nk) in n.iter().enumerate() {
        if s(nk, root)? != 0 {
            let (i, j) = ((k + 1) % 3, (k + 2) % 3);
            let o = |u0: &PVec, u1: &PVec| {
                let (u, v) = (vsub(u1, u0), vsub(p, u0));
                psub(&pmul(&u[i], &v[j]), &pmul(&u[j], &v[i]))
            };
            let (mut pos, mut neg) = (false, false);
            for (u0, u1) in [(a, b), (b, c), (c, a)] {
                match s(&o(u0, u1), root)? {
                    1 => pos = true,
                    -1 => neg = true,
                    _ => {}
                }
                if pos && neg {
                    return Ok(Met::No);
                }
            }
            return Ok(Met::Yes);
        }
    }
    Ok(Met::ZeroLength)
}

/// The decision for vertex `p` against triangle `abc`, every point given as `(start, end)`
/// and moving linearly over the frame (the triangle moves too). The cubic is
/// `f(t) = det[b − a, c − a, p − a]`; roots, multiplicities, the frame `(0, 1]` and the
/// parity rule are those of [`edge_pair_meet`].
pub(crate) fn vertex_face_meet(
    p: (Vec3Fix, Vec3Fix),
    a: (Vec3Fix, Vec3Fix),
    b: (Vec3Fix, Vec3Fix),
    c: (Vec3Fix, Vec3Fix),
    meter: &mut Meter,
) -> Result<FaceMeet, EdgeMeetError> {
    let pts = [lin(p.0, p.1), lin(a.0, a.1), lin(b.0, b.1), lin(c.0, c.1)];
    let (ba, ca, pa) = (
        vsub(&pts[2], &pts[1]),
        vsub(&pts[3], &pts[1]),
        vsub(&pts[0], &pts[1]),
    );
    let f = vdot(&pa, &vcross(&ba, &ca));
    meter.note(&f)?;
    if f.is_empty() {
        return Ok(FaceMeet {
            meet: EdgeMeet::Coplanar,
            zero_area: false,
        });
    }
    let (roots, _) = frame_roots(&f, meter)?;
    let (mut total, mut zero_area) = (0u32, false);
    for (mut root, m) in roots {
        match inside_at(&f, &mut root, &pts, meter)? {
            Met::Yes => total += m,
            Met::No => {}
            Met::ZeroLength => zero_area = true,
        }
    }
    Ok(FaceMeet {
        meet: if total % 2 == 1 {
            EdgeMeet::Event
        } else {
            EdgeMeet::NoEvent
        },
        zero_area,
    })
}

#[cfg(all(test, feature = "std"))]
mod tests {
    extern crate std;
    use super::*;
    use std::collections::BTreeMap;
    use std::string::String;

    /// Exact rational reference rows (see the module doc): two edges' endpoints at the frame
    /// start and end, the reference decision, and the case each row was built for.
    const CORPUS: &str = include_str!("../tests/fixtures/cloth_edge_pair_events.txt");

    fn fix(int: i128, shift: u32) -> Fix128 {
        let raw = int << (64 - shift);
        Fix128::from_raw((raw >> 64) as i64, raw as u64)
    }

    /// Every row of the reference corpus gets the reference decision (event, no event, or
    /// coplanar for the whole frame), with no undecided row; at least 2000 rows and every
    /// family the generator builds are compared, and the widest integer and deepest halving
    /// are printed against the derived bounds.
    #[test]
    fn every_row_of_the_exact_reference_corpus_gets_the_reference_decision() {
        let mut meter = Meter::default();
        let (mut rows, mut events, mut degenerate) = (0usize, 0usize, 0usize);
        let mut per_family: BTreeMap<String, usize> = BTreeMap::new();
        let mut wrong = std::vec::Vec::new();
        for line in CORPUS
            .lines()
            .filter(|l| !l.starts_with('#') && !l.is_empty())
        {
            let f: std::vec::Vec<&str> = line.split_whitespace().collect();
            assert_eq!(f.len(), 32, "{line}");
            let shift: u32 = f[1].parse().unwrap();
            let v: std::vec::Vec<i128> = f[2..26].iter().map(|x| x.parse().unwrap()).collect();
            let p = |k: usize| {
                Vec3Fix::new(
                    fix(v[3 * k], shift),
                    fix(v[3 * k + 1], shift),
                    fix(v[3 * k + 2], shift),
                )
            };
            let (event, fzero, degen) = (f[26] == "1", f[27] == "1", f[31] == "1");
            let want = if fzero {
                EdgeMeet::Coplanar
            } else if event {
                EdgeMeet::Event
            } else {
                EdgeMeet::NoEvent
            };
            let got = edge_pair_meet(
                (p(0), p(1)),
                (p(2), p(3)),
                (p(4), p(5)),
                (p(6), p(7)),
                &mut meter,
            );
            let want = PairMeet {
                meet: want,
                zero_length: degen,
            };
            if got != Ok(want) {
                wrong.push(std::format!("{} {:?} != {:?}", line, got, want));
            }
            rows += 1;
            events += usize::from(event);
            degenerate += usize::from(degen);
            *per_family.entry(String::from(f[0])).or_default() += 1;
        }
        std::eprintln!(
            "edge corpus: {rows} rows, {events} events, {degenerate} with a zero-length edge, families {per_family:?}, max bits {} (bound {MAX_BITS}), max depth {} (bound {MAX_DEPTH})",
            meter.max_bits, meter.max_depth
        );
        assert!(
            wrong.is_empty(),
            "{} rows differ:\n{}",
            wrong.len(),
            wrong.join("\n")
        );
        assert!(
            rows >= 2000 && events >= 300,
            "{rows} rows, {events} events"
        );
        assert!(
            degenerate >= 60,
            "{degenerate} rows with a zero-length edge"
        );
        assert_eq!(per_family.len(), 12, "{per_family:?}");
        // every row of the all-collapse family is a zero-length instant at t = 1, no event
        assert_eq!(per_family.get("collapse"), Some(&40));
    }
}
