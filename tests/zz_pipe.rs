//! scratch: the six pipe scenes (analytic_mpm2d_wall_corner.rs, the same field and drive) under today's rule or the disc rule.
//! RULE=today|disc, CELL (m), OFF (stand-off in cells), FRAMES (900; fewer only to try the test out) from the environment. One run a process
#![allow(dead_code)]
use alice_physics_core::math::Fix128;
use alice_physics_core::mpm2d::{probe, Mpm2d, Mpm2dConfig, Mpm2dMaterial, Mpm2dModel, V2};
use alice_physics_core::sdf_collider::ClosureSdfQuery;
fn fx(v: f64) -> Fix128 {
    Fix128::from_f64(v)
}
const RHO: f64 = 1000.0;
const G: f64 = 9.81;
/// The scene: a bent pipe from its numbers. A chamber of radius 0.06 about the inlet line
/// (its back a half circle about the inlet), narrowing over 0.06 m to a passage of radius 0.03;
/// the passage runs level to a bend about (0.45, 0.15) (inner point (0.42, 0.18), outer quarter
/// circle of radius 0.03), rises to y = 0.50 and opens into a room 0.04 < x < 0.60, y < 1.16.
/// Distances in metres, in `f32` as the walls are read.
mod narrow {
    /// the inlet: the start of the pipe's line
    pub const INLET: [f32; 2] = [0.12, 0.15];
    /// the bend: the level run ends and the rise starts
    pub const BEND: [f32; 2] = [0.45, 0.15];
    /// the height of the outlet
    pub const OUTLET: f32 = 0.50;
    /// the passage's radius
    const R: f32 = 0.03;
    /// the chamber: its radius, the run it keeps it for, the run it narrows over
    const CHAMBER: [f32; 3] = [0.06, 0.10, 0.06];
    /// the room: its side walls and its ceiling
    const ROOM: [f32; 3] = [0.04, 0.60, 1.16];

    /// The length of the pipe's line, inlet to outlet.
    pub fn length() -> f32 {
        (BEND[0] - INLET[0]) + (OUTLET - BEND[1])
    }

    fn sub(a: [f32; 2], b: [f32; 2]) -> [f32; 2] {
        [a[0] - b[0], a[1] - b[1]]
    }
    fn dot(a: [f32; 2], b: [f32; 2]) -> f32 {
        a[0] * b[0] + a[1] * b[1]
    }
    fn norm(a: [f32; 2]) -> f32 {
        dot(a, a).sqrt()
    }

    /// the wall's pieces, one closed loop: a segment `(a, b)`, or an arc `(centre, radius,
    /// sector)` whose sector says which points' nearest point lies on it (no trigonometry, so
    /// every platform reads the same field)
    enum Piece {
        Segment([f32; 2], [f32; 2]),
        Arc([f32; 2], f32, fn([f32; 2]) -> bool),
    }

    fn pieces() -> [Piece; 15] {
        let [ix, iy] = INLET;
        let [bx, by] = BEND;
        let [wide, keep, taper] = CHAMBER;
        let (k1, k2) = (ix + keep, ix + keep + taper);
        let [left, right, top] = ROOM;
        let s = |a: [f32; 2], b: [f32; 2]| Piece::Segment(a, b);
        [
            s([ix, iy + wide], [k1, iy + wide]),
            s([k1, iy + wide], [k2, iy + R]),
            s([k2, iy + R], [bx - R, by + R]),
            s([bx - R, by + R], [bx - R, OUTLET]),
            s([bx - R, OUTLET], [left, OUTLET]),
            s([left, OUTLET], [left, top]),
            s([left, top], [right, top]),
            s([right, top], [right, OUTLET]),
            s([right, OUTLET], [bx + R, OUTLET]),
            s([bx + R, OUTLET], [bx + R, by]),
            // the bend's outer quarter: below and beyond the bend point
            Piece::Arc(BEND, R, |x| x[0] >= BEND[0] && x[1] <= BEND[1]),
            s([bx, by - R], [k2, iy - R]),
            s([k2, iy - R], [k1, iy - wide]),
            s([k1, iy - wide], [ix, iy - wide]),
            // the chamber's back: the half behind the inlet
            Piece::Arc(INLET, CHAMBER[0], |x| x[0] <= INLET[0]),
        ]
    }

    /// the nearest point of a piece to `x` (`None`: an arc whose sector does not hold `x`)
    fn nearest_on(p: &Piece, x: [f32; 2]) -> Option<[f32; 2]> {
        match *p {
            Piece::Segment(a, b) => {
                let ab = sub(b, a);
                let t = (dot(sub(x, a), ab) / dot(ab, ab)).clamp(0.0, 1.0);
                Some([a[0] + t * ab[0], a[1] + t * ab[1]])
            }
            Piece::Arc(c, r, sector) => {
                if !sector(x) {
                    return None;
                }
                let d = sub(x, c);
                let len = norm(d);
                Some(if len > 0.0 {
                    [c[0] + d[0] / len * r, c[1] + d[1] / len * r]
                } else {
                    [c[0], c[1] - r]
                })
            }
        }
    }

    /// the chamber's or passage's radius at `x` along the level run
    fn level_radius(along: f32) -> f32 {
        let [wide, keep, taper] = CHAMBER;
        if along <= keep {
            wide
        } else if along >= keep + taper {
            R
        } else {
            wide + (R - wide) * ((along - keep) / taper)
        }
    }

    /// whether `x` is in the free space: the room (above the outlet, inside its walls), the rise
    /// (|x − bend x| < R, up to the outlet), the bend's quarter circle, the level run (|y − inlet
    /// y| below the run's radius there), or the chamber's back (within its radius of the inlet)
    fn free(x: [f32; 2]) -> bool {
        let [ix, iy] = INLET;
        let [bx, by] = BEND;
        let [left, right, top] = ROOM;
        if x[0] <= left || x[0] >= right || x[1] >= top {
            return false;
        }
        if x[1] > OUTLET {
            return true;
        }
        let rise = (x[0] - bx).abs() < R && x[1] >= by;
        let bend = x[0] >= bx && x[1] < by && norm(sub(x, BEND)) < R;
        let level = x[0] >= ix && x[0] <= bx && (x[1] - iy).abs() < level_radius(x[0] - ix);
        let back = x[0] < ix && norm(sub(x, INLET)) < CHAMBER[0];
        rise || bend || level || back
    }

    /// The free space at `x`: the distance to the nearest wall (positive in the free space) and
    /// the unit direction further into it.
    pub fn free_space(x: [f32; 2]) -> (f32, [f32; 2]) {
        let (mut d, mut q) = (f32::INFINITY, x);
        for p in pieces().iter() {
            let Some(c) = nearest_on(p, x) else { continue };
            let e = norm(sub(x, c));
            if e < d {
                (d, q) = (e, c);
            }
        }
        let sign = if free(x) { 1.0 } else { -1.0 };
        let n = if d > 0.0 {
            [sign * (x[0] - q[0]) / d, sign * (x[1] - q[1]) / d]
        } else {
            [0.0, 1.0]
        };
        (sign * d, n)
    }

    /// The distance to the felt wall itself (the solid moved back by `off` first, then measured): the field's value plus `off`
    /// is that everywhere but round the three right-angled corners of the solid, where its level lines stay sharp
    pub fn felt(x: [f32; 2], off: f32, own: bool) -> (f32, [f32; 2]) {
        let (d, n) = free_space(x);
        // corner point, the way out of the solid, the two pieces that meet there
        let corners = [
            ([BEND[0] - R - off, BEND[1] + R + off], [1.0, -1.0], [2usize, 3]),
            ([BEND[0] - R - off, OUTLET - off], [1.0, 1.0], [3, 4]),
            ([BEND[0] + R + off, OUTLET - off], [-1.0, 1.0], [8, 9]),
        ];
        let (mut best, mut to, mut gone, mut any) = (f32::INFINITY, n, [false; 15], false);
        for (c, s, [a, b]) in corners {
            let q = sub(x, c);
            if q[0] * s[0] >= 0.0 && q[1] * s[1] >= 0.0 {
                let e = norm(q);
                (any, gone[a], gone[b]) = (true, true, true);
                if e < best {
                    (best, to) = (e, if e > 0.0 { [q[0] / e, q[1] / e] } else { [s[0] * f32::sqrt(0.5), s[1] * f32::sqrt(0.5)] });
                }
            }
        }
        if !own || !any {
            return (d + off, n);
        }
        for (k, p) in pieces().iter().enumerate() {
            if gone[k] {
                continue;
            }
            let Some(c) = nearest_on(p, x) else { continue };
            let e = norm(sub(x, c));
            if !free(x) && e <= -d {
                // in the drawn solid and nearest to another of its faces
                return (d + off, n);
            }
            if e + off < best && e > 0.0 {
                (best, to) = (e + off, [(x[0] - c[0]) / e, (x[1] - c[1]) / e]);
            }
        }
        (best, to)
    }

    /// Where `x` is along the pipe's line (m from the inlet) and the line's way there: the level
    /// run or the rise, whichever is nearer (the rise goes on above the outlet).
    pub fn along(x: [f32; 2]) -> (f32, [f32; 2]) {
        // the nearest point of the level run (the segment inlet → bend, by projection)
        let run = sub(BEND, INLET);
        let t = (dot(sub(x, INLET), run) / dot(run, run)).clamp(0.0, 1.0);
        let level = [INLET[0] + t * run[0], INLET[1] + t * run[1]];
        let rise = [BEND[0], x[1].max(BEND[1])];
        let to = |c: [f32; 2]| dot(sub(c, x), sub(c, x));
        if to(level) <= to(rise) {
            (level[0] - INLET[0], [1.0, 0.0])
        } else {
            (BEND[0] - INLET[0] + rise[1] - BEND[1], [0.0, 1.0])
        }
    }

    /// The way the pipe leads at `x`: round the bend in the wedge beyond and below it, else
    /// along the line.
    pub fn flow(x: [f32; 2]) -> [f32; 2] {
        let r = sub(x, BEND);
        if r[0] > 0.0 && r[1] < 0.0 {
            let len = norm(r);
            return [-r[1] / len, r[0] / len];
        }
        along(x).1
    }
}

/// The scene: a bent pipe from its numbers. A chamber of radius 0.06 about the inlet line
/// (its back a half circle about the inlet), narrowing over 0.06 m to a passage of radius 0.03;
/// the passage runs level to a bend about (0.45, 0.15) (inner point (0.42, 0.18), outer quarter
/// circle of radius 0.03), rises to y = 0.50 and opens into a room 0.04 < x < 0.60, y < 1.16.
/// Distances in metres, in `f64` as the walls are read.
mod narrow64 {
    /// the inlet: the start of the pipe's line
    pub const INLET: [f64; 2] = [0.12, 0.15];
    /// the bend: the level run ends and the rise starts
    pub const BEND: [f64; 2] = [0.45, 0.15];
    /// the height of the outlet
    pub const OUTLET: f64 = 0.50;
    /// the passage's radius
    const R: f64 = 0.03;
    /// the chamber: its radius, the run it keeps it for, the run it narrows over
    const CHAMBER: [f64; 3] = [0.06, 0.10, 0.06];
    /// the room: its side walls and its ceiling
    const ROOM: [f64; 3] = [0.04, 0.60, 1.16];

    /// The length of the pipe's line, inlet to outlet.
    pub fn length() -> f64 {
        (BEND[0] - INLET[0]) + (OUTLET - BEND[1])
    }

    fn sub(a: [f64; 2], b: [f64; 2]) -> [f64; 2] {
        [a[0] - b[0], a[1] - b[1]]
    }
    fn dot(a: [f64; 2], b: [f64; 2]) -> f64 {
        a[0] * b[0] + a[1] * b[1]
    }
    fn norm(a: [f64; 2]) -> f64 {
        dot(a, a).sqrt()
    }

    /// the wall's pieces, one closed loop: a segment `(a, b)`, or an arc `(centre, radius,
    /// sector)` whose sector says which points' nearest point lies on it (no trigonometry, so
    /// every platform reads the same field)
    enum Piece {
        Segment([f64; 2], [f64; 2]),
        Arc([f64; 2], f64, fn([f64; 2]) -> bool),
    }

    fn pieces() -> [Piece; 15] {
        let [ix, iy] = INLET;
        let [bx, by] = BEND;
        let [wide, keep, taper] = CHAMBER;
        let (k1, k2) = (ix + keep, ix + keep + taper);
        let [left, right, top] = ROOM;
        let s = |a: [f64; 2], b: [f64; 2]| Piece::Segment(a, b);
        [
            s([ix, iy + wide], [k1, iy + wide]),
            s([k1, iy + wide], [k2, iy + R]),
            s([k2, iy + R], [bx - R, by + R]),
            s([bx - R, by + R], [bx - R, OUTLET]),
            s([bx - R, OUTLET], [left, OUTLET]),
            s([left, OUTLET], [left, top]),
            s([left, top], [right, top]),
            s([right, top], [right, OUTLET]),
            s([right, OUTLET], [bx + R, OUTLET]),
            s([bx + R, OUTLET], [bx + R, by]),
            // the bend's outer quarter: below and beyond the bend point
            Piece::Arc(BEND, R, |x| x[0] >= BEND[0] && x[1] <= BEND[1]),
            s([bx, by - R], [k2, iy - R]),
            s([k2, iy - R], [k1, iy - wide]),
            s([k1, iy - wide], [ix, iy - wide]),
            // the chamber's back: the half behind the inlet
            Piece::Arc(INLET, CHAMBER[0], |x| x[0] <= INLET[0]),
        ]
    }

    /// the nearest point of a piece to `x` (`None`: an arc whose sector does not hold `x`)
    fn nearest_on(p: &Piece, x: [f64; 2]) -> Option<[f64; 2]> {
        match *p {
            Piece::Segment(a, b) => {
                let ab = sub(b, a);
                let t = (dot(sub(x, a), ab) / dot(ab, ab)).clamp(0.0, 1.0);
                Some([a[0] + t * ab[0], a[1] + t * ab[1]])
            }
            Piece::Arc(c, r, sector) => {
                if !sector(x) {
                    return None;
                }
                let d = sub(x, c);
                let len = norm(d);
                Some(if len > 0.0 {
                    [c[0] + d[0] / len * r, c[1] + d[1] / len * r]
                } else {
                    [c[0], c[1] - r]
                })
            }
        }
    }

    /// the chamber's or passage's radius at `x` along the level run
    fn level_radius(along: f64) -> f64 {
        let [wide, keep, taper] = CHAMBER;
        if along <= keep {
            wide
        } else if along >= keep + taper {
            R
        } else {
            wide + (R - wide) * ((along - keep) / taper)
        }
    }

    /// whether `x` is in the free space: the room (above the outlet, inside its walls), the rise
    /// (|x − bend x| < R, up to the outlet), the bend's quarter circle, the level run (|y − inlet
    /// y| below the run's radius there), or the chamber's back (within its radius of the inlet)
    fn free(x: [f64; 2]) -> bool {
        let [ix, iy] = INLET;
        let [bx, by] = BEND;
        let [left, right, top] = ROOM;
        if x[0] <= left || x[0] >= right || x[1] >= top {
            return false;
        }
        if x[1] > OUTLET {
            return true;
        }
        let rise = (x[0] - bx).abs() < R && x[1] >= by;
        let bend = x[0] >= bx && x[1] < by && norm(sub(x, BEND)) < R;
        let level = x[0] >= ix && x[0] <= bx && (x[1] - iy).abs() < level_radius(x[0] - ix);
        let back = x[0] < ix && norm(sub(x, INLET)) < CHAMBER[0];
        rise || bend || level || back
    }

    /// The free space at `x`: the distance to the nearest wall (positive in the free space) and
    /// the unit direction further into it.
    pub fn free_space(x: [f64; 2]) -> (f64, [f64; 2]) {
        let (mut d, mut q) = (f64::INFINITY, x);
        for p in pieces().iter() {
            let Some(c) = nearest_on(p, x) else { continue };
            let e = norm(sub(x, c));
            if e < d {
                (d, q) = (e, c);
            }
        }
        let sign = if free(x) { 1.0 } else { -1.0 };
        let n = if d > 0.0 {
            [sign * (x[0] - q[0]) / d, sign * (x[1] - q[1]) / d]
        } else {
            [0.0, 1.0]
        };
        (sign * d, n)
    }

    /// The distance to the felt wall itself (the solid moved back by `off` first, then measured): the field's value plus `off`
    /// is that everywhere but round the three right-angled corners of the solid, where its level lines stay sharp
    pub fn felt(x: [f64; 2], off: f64, own: bool) -> (f64, [f64; 2]) {
        let (d, n) = free_space(x);
        // corner point, the way out of the solid, the two pieces that meet there
        let corners = [
            ([BEND[0] - R - off, BEND[1] + R + off], [1.0, -1.0], [2usize, 3]),
            ([BEND[0] - R - off, OUTLET - off], [1.0, 1.0], [3, 4]),
            ([BEND[0] + R + off, OUTLET - off], [-1.0, 1.0], [8, 9]),
        ];
        let (mut best, mut to, mut gone, mut any) = (f64::INFINITY, n, [false; 15], false);
        for (c, s, [a, b]) in corners {
            let q = sub(x, c);
            if q[0] * s[0] >= 0.0 && q[1] * s[1] >= 0.0 {
                let e = norm(q);
                (any, gone[a], gone[b]) = (true, true, true);
                if e < best {
                    (best, to) = (e, if e > 0.0 { [q[0] / e, q[1] / e] } else { [s[0] * f64::sqrt(0.5), s[1] * f64::sqrt(0.5)] });
                }
            }
        }
        if !own || !any {
            return (d + off, n);
        }
        for (k, p) in pieces().iter().enumerate() {
            if gone[k] {
                continue;
            }
            let Some(c) = nearest_on(p, x) else { continue };
            let e = norm(sub(x, c));
            if !free(x) && e <= -d {
                // in the drawn solid and nearest to another of its faces
                return (d + off, n);
            }
            if e + off < best && e > 0.0 {
                (best, to) = (e + off, [(x[0] - c[0]) / e, (x[1] - c[1]) / e]);
            }
        }
        (best, to)
    }

    /// Where `x` is along the pipe's line (m from the inlet) and the line's way there: the level
    /// run or the rise, whichever is nearer (the rise goes on above the outlet).
    pub fn along(x: [f64; 2]) -> (f64, [f64; 2]) {
        // the nearest point of the level run (the segment inlet → bend, by projection)
        let run = sub(BEND, INLET);
        let t = (dot(sub(x, INLET), run) / dot(run, run)).clamp(0.0, 1.0);
        let level = [INLET[0] + t * run[0], INLET[1] + t * run[1]];
        let rise = [BEND[0], x[1].max(BEND[1])];
        let to = |c: [f64; 2]| dot(sub(c, x), sub(c, x));
        if to(level) <= to(rise) {
            (level[0] - INLET[0], [1.0, 0.0])
        } else {
            (BEND[0] - INLET[0] + rise[1] - BEND[1], [0.0, 1.0])
        }
    }

    /// The way the pipe leads at `x`: round the bend in the wedge beyond and below it, else
    /// along the line.
    pub fn flow(x: [f64; 2]) -> [f64; 2] {
        let r = sub(x, BEND);
        if r[0] > 0.0 && r[1] < 0.0 {
            let len = norm(r);
            return [-r[1] / len, r[0] / len];
        }
        along(x).1
    }
}


const E: f64 = 2.0e4;
const NU: f64 = 0.4;
fn env(key: &str) -> Option<String> {
    std::env::var(key).ok()
}
/// The pipe with its corners rounded to the radius `q` (m, of the drawn solid): the bend turns about one centre with the passage 0.06 wide all
/// round, the ends of the narrowing and both lips are rounded by the same radius. The distance to the nearest wall, positive in the free space,
/// and the way further into it
mod round64 {
    type V = [f64; 2];
    enum Piece {
        Line(V, V),
        /// centre, radius, and the two directions the sector lies between, anticlockwise from the first to the second (less than half a turn)
        Arc(V, f64, V, V),
    }
    fn cross(a: V, b: V) -> f64 {
        a[0] * b[1] - a[1] * b[0]
    }
    fn sub(a: V, b: V) -> V {
        [a[0] - b[0], a[1] - b[1]]
    }
    fn norm(a: V) -> f64 {
        (a[0] * a[0] + a[1] * a[1]).sqrt()
    }
    /// the centres: the bend, the two blunt corners, the two lips; and where the blunt ones touch the slope
    fn centres(q: f64) -> ([V; 5], [V; 2]) {
        let s = 5f64.sqrt();
        let x = 0.28 + q * (s - 2.0);
        (
            [[0.42 - q, 0.18 + q], [x, 0.18 + q], [x, 0.12 - q], [0.42 - q, 0.50 - q], [0.48 + q, 0.50 - q]],
            [[x - q / s, 0.18 + q - 2.0 * q / s], [x - q / s, 0.12 - q + 2.0 * q / s]],
        )
    }
    fn pieces(q: f64) -> Vec<Piece> {
        use Piece::{Arc, Line};
        let ([b, u, d, l, r], [tu, td]) = centres(q);
        let s = 5f64.sqrt();
        vec![
            Line([0.12, 0.21], [0.22, 0.21]),
            Line([0.22, 0.21], tu),
            Arc(u, q, [-1.0 / s, -2.0 / s], [0.0, -1.0]),
            Line([u[0], 0.18], [b[0], 0.18]),
            Arc(b, q, [0.0, -1.0], [1.0, 0.0]),
            Line([0.42, b[1]], [0.42, l[1]]),
            Arc(l, q, [1.0, 0.0], [0.0, 1.0]),
            Line([l[0], 0.50], [0.04, 0.50]),
            Line([0.04, 0.50], [0.04, 1.16]),
            Line([0.04, 1.16], [0.60, 1.16]),
            Line([0.60, 1.16], [0.60, 0.50]),
            Line([0.60, 0.50], [r[0], 0.50]),
            Arc(r, q, [0.0, 1.0], [-1.0, 0.0]),
            Line([0.48, r[1]], [0.48, b[1]]),
            Arc(b, 0.06 + q, [0.0, -1.0], [1.0, 0.0]),
            Line([b[0], 0.12], [d[0], 0.12]),
            Arc(d, q, [0.0, 1.0], [-1.0 / s, 2.0 / s]),
            Line(td, [0.22, 0.09]),
            Line([0.22, 0.09], [0.12, 0.09]),
        ]
    }
    fn free(x: V, q: f64) -> bool {
        let ([b, u, d, l, r], [tu, td]) = centres(q);
        if x[0] <= 0.04 || x[0] >= 0.60 || x[1] >= 1.16 {
            return false;
        }
        if x[1] > 0.50 {
            return true;
        }
        let from = |c: V| norm(sub(x, c));
        if x[0] > b[0] && x[1] < b[1] {
            return from(b) > q && from(b) < 0.06 + q;
        }
        // the corners' rounded-off bits
        let lip = x[1] > l[1] && ((x[0] > l[0] && x[0] <= 0.42 && from(l) > q) || (x[0] < r[0] && x[0] >= 0.48 && from(r) > q));
        let up = x[0] > tu[0] && x[0] < u[0] && x[1] < u[1] && x[1] > 0.15 && from(u) > q;
        let down = x[0] > td[0] && x[0] < d[0] && x[1] > d[1] && x[1] <= 0.15 && from(d) > q;
        let rise = x[0] > 0.42 && x[0] < 0.48 && x[1] >= b[1];
        let along = x[0] - 0.12;
        let half = if along <= 0.10 { 0.06 } else if along >= 0.16 { 0.03 } else { 0.06 - (along - 0.10) / 2.0 };
        let level = x[0] >= 0.12 && x[0] <= b[0] && (x[1] - 0.15).abs() < half;
        let back = x[0] < 0.12 && norm(sub(x, [0.12, 0.15])) < 0.06;
        lip || up || down || rise || level || back
    }
    pub fn free_space(x: V, q: f64) -> (f64, V) {
        let (mut best, mut at) = (f64::INFINITY, x);
        let mut near = |c: V| {
            let e = norm(sub(x, c));
            if e < best {
                (best, at) = (e, c);
            }
        };
        for p in pieces(q) {
            match p {
                Piece::Line(a, b) => {
                    let t = sub(b, a);
                    let u = (((x[0] - a[0]) * t[0] + (x[1] - a[1]) * t[1]) / (t[0] * t[0] + t[1] * t[1])).clamp(0.0, 1.0);
                    near([a[0] + u * t[0], a[1] + u * t[1]]);
                }
                Piece::Arc(c, r, from, to) => {
                    let w = sub(x, c);
                    let e = norm(w);
                    if e > 0.0 && cross(from, w) >= 0.0 && cross(w, to) >= 0.0 {
                        near([c[0] + w[0] / e * r, c[1] + w[1] / e * r]);
                    }
                }
            }
        }
        // the chamber's back
        let w = sub(x, [0.12, 0.15]);
        let e = norm(w);
        if e > 0.0 && w[0] <= 0.0 {
            near([0.12 + w[0] / e * 0.06, 0.15 + w[1] / e * 0.06]);
        }
        let sign = if free(x, q) { 1.0 } else { -1.0 };
        (sign * best, if best > 0.0 { [sign * (x[0] - at[0]) / best, sign * (x[1] - at[1]) / best] } else { [0.0, 1.0] })
    }
}
/// the rounded field: its sign agrees with a walk round the wall, its value with the gradient, and at a tiny radius it is the old pipe's
#[test]
fn the_rounded_field_is_a_distance() {
    let mut seen = 0;
    for q in [0.01, 0.02, 0.04] {
        let mut jump = 0.0f64;
        for i in 0..280 {
            for j in 0..260 {
                let x = [0.0603 + f64::from(i) * 0.0017, 0.0607 + f64::from(j) * 0.0019];
                let (d, n) = round64::free_space(x, q);
                let h = 1e-6;
                let y = round64::free_space([x[0] + h * n[0], x[1] + h * n[1]], q).0;
                if d.abs() > 1e-4 && d < 0.024 && d > -0.009 {
                    // one way along the normal the distance grows by as much; the skeleton is left out by the bounds
                    jump = jump.max(((y - d) / h - 1.0).abs());
                    seen += 1;
                }
                // two neighbours differ by at most their distance: no jump of the sign anywhere
                let z = round64::free_space([x[0] + 0.0017, x[1]], q).0;
                assert!((z - d).abs() <= 0.0017 + 1e-12, "q {q} at {x:?}: {d} then {z}");
                let z = round64::free_space([x[0], x[1] + 0.0019], q).0;
                assert!((z - d).abs() <= 0.0019 + 1e-12, "q {q} at {x:?}: {d} then {z}");
            }
        }
        assert!(jump < 1e-3, "q {q}: slope off by {jump}");
        // the passage is 0.06 wide half way round the bend
        let m = (0.03 + q) / 2f64.sqrt();
        assert!((round64::free_space([0.42 - q + m, 0.18 + q - m], q).0 - 0.03).abs() < 1e-12);
    }
    assert!(seen > 20_000, "{seen}");
}
/// the two fields agree away from the corners' quadrants, the felt one is never the smaller, and its slope is 1 (the last: what makes it a distance)
#[test]
fn the_felt_field_is_a_distance() {
    let (mut seen, mut differ) = (0, 0);
    for off in [0.005, 0.01, 0.02] {
        for i in 0..240 {
            for j in 0..440 {
                let x = [0.3601 + f64::from(i) * 0.0007, 0.1301 + f64::from(j) * 0.0011];
                let (a, _) = narrow64::felt(x, off, false);
                let (b, n) = narrow64::felt(x, off, true);
                if b <= 0.0 {
                    continue;
                }
                seen += 1;
                differ += usize::from((a - b).abs() > 1e-9);
                assert!(b >= a - 1e-9, "{x:?} {off}: {b} < {a}");
                // one step of length b against the normal lands on the wall
                let y = [x[0] - n[0] * b, x[1] - n[1] * b];
                assert!(narrow64::felt(y, off, true).0.abs() < 1e-9, "{x:?} {off}: the wall is not {b} away along {n:?}");
            }
        }
    }
    assert!(seen > 50_000 && differ > 1_000, "compared {seen}, of which {differ} differ");
}
/// the seconds this thread has had on a processor: other programs' load does not count
fn thread_seconds() -> f64 {
    #[repr(C)]
    struct Spec {
        s: i64,
        ns: i64,
    }
    extern "C" {
        fn clock_gettime(id: i32, t: *mut Spec) -> i32;
    }
    let mut t = Spec { s: 0, ns: 0 };
    // SAFETY: the call writes one timespec (two 64-bit numbers on the 64-bit targets used here)
    let rc = unsafe { clock_gettime(if cfg!(target_os = "macos") { 16 } else { 3 }, &raw mut t) };
    assert_eq!(rc, 0, "clock_gettime");
    t.s as f64 + t.ns as f64 * 1e-9
}
#[test]
fn pipe() {
    let cell: f64 = env("CELL").expect("CELL").parse().expect("CELL");
    let off_cells: f64 = env("OFF").expect("OFF").parse().expect("OFF");
    let frames: usize = env("FRAMES").map_or(900, |f| f.parse().expect("FRAMES"));
    let rule = env("RULE").expect("RULE");
    let own = env("FIELD").as_deref() == Some("own");
    // ROUND (m): the pipe with its corners rounded to this radius (round64); unset: the pipe as it is
    let round: Option<f64> = env("ROUND").map(|v| v.parse().expect("ROUND"));
    let field = move |x: [f32; 2], off: f32| match round {
        None => narrow::felt(x, off, own),
        Some(q) => {
            let (d, n) = round64::free_space([f64::from(x[0]), f64::from(x[1])], q);
            ((d + f64::from(off)) as f32, n.map(|v| v as f32))
        }
    };
    let name = format!("{rule}{}{}", if own { "+own distance" } else { "" }, round.map_or(String::new(), |q| format!(" round {}", q * 1e3)));
    let base: f64 = env("SWEEPS").map_or(30.0, |v| v.parse().expect("SWEEPS"));
    // PER: particles along a cell; a disc's radius is half their distance
    let per: usize = env("PER").map_or(2, |v| v.parse().expect("PER"));
    let radius = match rule.as_str() {
        "today" => 0.0,
        "disc" => {
            probe::set([6.0, base, 1.0, 1.0, 0.0, 0.0]);
            probe::set_warm(true);
            probe::set_corner(0.5 / per as f64, false, false, 4);
            0.5 / per as f64
        }
        r => panic!("RULE={r}"),
    };
    let wave = (E / ((1.0 - NU * NU) * RHO)).sqrt();
    // SPLIT: the step divided by this
    let per_frame = (wave * 3.0 / (cell * 60.0)).ceil() as usize * env("SPLIT").map_or(1, |v| v.parse::<usize>().expect("SPLIT"));
    // OWN: the share of its own speed a particle keeps, from the start of the drive
    let own_share: f64 = env("OWN").map_or(0.0, |v| v.parse().expect("OWN"));
    let mut w = Mpm2d::new(
        Mpm2dConfig {
            origin: [Fix128::ZERO; 2],
            cell: fx(cell),
            nodes: [(0.64 / cell).round() as usize, (1.2 / cell).round() as usize],
            gravity: [Fix128::ZERO, fx(-G)],
            dt: fx(1.0 / (60.0 * per_frame as f64)),
            ground: None,
        },
        Mpm2dMaterial::new(fx(E), fx(NU), fx(RHO), Mpm2dModel::NeoHookean),
    )
    .expect("world");
    let off = (off_cells * cell) as f32;
    let walls = ClosureSdfQuery::new(
        move |x: f32, y: f32, _z: f32| field([x, y], off).0,
        move |x: f32, y: f32, _z: f32| {
            let n = field([x, y], off).1;
            (n[0], n[1], 0.0)
        },
    );
    w.set_walls_from_sdf(&walls, fx(env("MU").map_or(0.03, |v| v.parse().expect("MU")))).expect("walls");
    if rule == "disc" {
        w.zz_field(move |x: V2| {
            let (d, n) = field([x[0].to_f32(), x[1].to_f32()], off);
            (Fix128::from_f32(d), [Fix128::from_f32(n[0]), Fix128::from_f32(n[1])])
        });
    }
    // SHIFT (m): the body further along the pipe, so that every disc starts outside the wall
    let shift: f64 = env("SHIFT").map_or(0.0, |v| v.parse().expect("SHIFT"));
    let (half, centre) = ([0.06, 0.05], [0.12 - 0.04 + 0.06 + shift, 0.15]);
    w.seed(
        |x: V2| fx(((x[0].to_f64() - centre[0]).abs() - half[0]).max((x[1].to_f64() - centre[1]).abs() - half[1])),
        per,
    );
    let count = w.particles().len();
    if env("BORN").is_some() {
        probe::set_born(Some(w.particles().iter().map(|p| p.x).collect()));
    }
    assert!(count > 0, "no particle");
    // the test's own reading, in f64: cells past the felt wall, of a centre
    let past = |x: [f64; 2]| match round {
        None => -narrow64::felt(x, off_cells * cell, own).0 / cell,
        Some(q) => -(round64::free_space(x, q).0 + off_cells * cell) / cell,
    };
    let born: Vec<[f64; 2]> = w.particles().iter().map(|p| [p.x[0].to_f64(), p.x[1].to_f64()]).collect();
    let start = w.particles().iter().map(|p| past([p.x[0].to_f64(), p.x[1].to_f64()])).fold(f64::MIN, f64::max) + radius;
    println!("PIPE {name} cell {} off {off_cells} shift {shift}: at the start the deepest {} is {start:+.3} cell past the wall", cell * 1e3, if radius > 0.0 { "disc" } else { "centre" });
    // MORE=1: a refused step is solved again from the same state with more sweeps (a refused step changes nothing)
    let more = env("MORE").is_some();
    // EVERY (s): the motion and what took the energy, that often from the start of the drive. SWEEPS instead of 30
    let every: f64 = env("EVERY").map_or(0.0, |v| v.parse().expect("EVERY"));
    let (mut lost_by, mut net) = ([0.0f64; 12], [0.0f64; 4]);
    let mut near_file = env("NEAR").map(|p| std::io::BufWriter::new(std::fs::File::create(p).expect("NEAR")));
    let mut book = [0.0f64; 8];
    let (mut again_loss, mut again_heads) = (0.0f64, 0u64);
    let (mut kept, mut heads) = ([0.0f64; 8], [0u64; 8]);
    probe::count(every > 0.0 && rule == "disc");
    let (mut took, mut rub) = ([0.0f64; 4], 0.0f64);
    let (mut again, mut worst_sweeps) = (0usize, 0.0f64);
    // the felt wall's corners: the solid's corner points moved back by the stand-off
    let b = off_cells * cell;
    let corners = [[0.42 - b, 0.18 + b], [0.42 - b, 0.50 - b]];
    // SIDE=1: contact on the particles' own pieces. The wall's sharp corners: the bend's inner one, both lips, and the narrowing's ends
    if env("SIDE").is_some() {
        let o = off_cells * cell;
        // where the narrowing meets the passage the solid's corner is blunt (its faces turn by atan(1/2)); moved back by the stand-off along both faces
        let blunt = o * (0.5f64.atan() / 2.0).tan();
        probe::set_side(Some((fx(0.5 * cell / per as f64), [[0.42 - o, 0.18 + o], [0.42 - o, 0.50 - o], [0.48 + o, 0.50 - o], [0.28 + blunt, 0.18 + o], [0.28 + blunt, 0.12 - o]].into_iter().map(|c| [fx(c[0]), fx(c[1])]).collect())));
    }
    let length = narrow::length();
    let (mut deep, mut deep32, mut when, mut place) = (f64::NEG_INFINITY, f64::NEG_INFINITY, 0usize, [0.0; 2]);
    let (mut near, mut under, mut at_corner) = ([f64::INFINITY; 2], [0usize; 2], [f64::NEG_INFINITY; 2]);
    let (mut rn, mut rt, mut rounds, mut full, mut faces) = (0.0f64, 0.0f64, 0.0f64, 0usize, 0.0f64);
    let (mut steps, mut refused, mut spent, mut way) = (0usize, String::new(), 0.0f64, Vec::new());
    // where the head, the mean and the tail are along the pipe after each frame (m)
    let mut went: Vec<[f64; 3]> = Vec::new();
    // QUIET=1: without the measures, and the time of every frame's steps
    probe::set_quiet(env("QUIET").is_some());
    let mut frame_ms: Vec<f64> = Vec::new();
    let (mut frame_cpu, mut worked): (Vec<f64>, f64) = (Vec::new(), 0.0);
    let ramp = env("RAMP").is_some();
    let lift = env("LIFT").map_or(30, |v| (v.parse::<f64>().expect("LIFT") * 60.0).round() as i64);
    let tap: Option<usize> = env("TAP").map(|v| (v.parse::<f64>().expect("TAP") * 60.0).round() as usize);
    'run: for f in 0..frames {
        let (spent_before, worked_before) = (spent, worked);
        if env("PROFILE").is_some() && (f == 60 || f == 300) {
            probe::set_clock(Some(thread_seconds));
        }
        // TAP (s): the drive on for that long, off for a second, then on to the end
        let hold = (300..600).contains(&f) && tap.is_none_or(|q| f < 300 + q || f >= 360 + q);
        probe::set_own(if f >= 300 { own_share } else { 0.0 });
        probe::set_plain(f >= 300 && env("PLAIN").is_some());
        if f == 300 {
            probe::forget();
        }
        // RAMP=2: the drive raised evenly over 2 s, kept for 1 s, lifted for half a second, then on in full
        let (hold, share) = if ramp {
            let since = f as i64 - 300;
            if since == 180 || since == 180 + lift {
                let a: Vec<f64> = w.particles().iter().map(|p| f64::from(narrow::along([p.x[0].to_f32(), p.x[1].to_f32()]).0) * 1e3).collect();
                println!("REST {name} cell {} off {off_cells}: {}: mean way {:.1} mm, head {:.1}, mean speed {:.4} m/s", cell * 1e3, if since == 180 { "after 1 s of the full drive, reached slowly" } else { "when the full drive comes on" }, a.iter().sum::<f64>() / a.len() as f64, a.iter().copied().fold(f64::MIN, f64::max), w.momentum().iter().map(|q| q.to_f64().powi(2)).sum::<f64>().sqrt() / w.mass().to_f64());
            }
            ((0..180).contains(&since) || since >= 180 + lift, if since < 120 { (since as f64 + 1.0).max(0.0) / 120.0 } else { 1.0 })
        } else {
            (hold, 1.0)
        };
        for _ in 0..per_frame {
            let loads: Vec<(usize, V2)> = if hold {
                w.particles()
                    .iter()
                    .enumerate()
                    .filter_map(|(i, p)| {
                        let x = [p.x[0].to_f32(), p.x[1].to_f32()];
                        (narrow::along(x).0 < length).then(|| {
                            let (to, force) = (narrow::flow(x), p.mass * fx(20.0 * share));
                            (i, [force * fx(f64::from(to[0])), force * fx(f64::from(to[1]))])
                        })
                    })
                    .collect()
            } else {
                Vec::new()
            };
            let before: Vec<V2> = if every > 0.0 { w.particles().iter().map(|p| p.x).collect() } else { Vec::new() };
            let (clock, work) = (std::time::Instant::now(), thread_seconds());
            let mut done = if hold { w.step_with_loads(&loads) } else { w.step() };
            spent += clock.elapsed().as_secs_f64();
            worked += thread_seconds() - work;
            if done.is_err() && env("TRACE").is_some() {
                // is the closeness of two neighbours the material's own? the distance to the next particle in the row and in the column over the
                // distance at the start, against the stretch of the same line by F (the mean of the two particles')
                {
                    let ps = w.particles();
                    let h = cell / 2.0;
                    let mut seen: Vec<(f64, f64, f64, usize, usize, f64)> = Vec::new();
                    for k in 0..ps.len() {
                        for j in 0..ps.len() {
                            let o = [0, 1].map(|r| born[j][r] - born[k][r]);
                            if !((o[0] - h).abs() < 1e-6 && o[1].abs() < 1e-6 || (o[1] - h).abs() < 1e-6 && o[0].abs() < 1e-6) {
                                continue;
                            }
                            let d = [0, 1].map(|r| ps[j].x[r].to_f64() - ps[k].x[r].to_f64());
                            let f = [0, 1].map(|r| (0..2).map(|c| 0.5 * (ps[k].f[r][c].to_f64() + ps[j].f[r][c].to_f64()) * o[c]).sum::<f64>());
                            let wall = past([ps[k].x[0].to_f64(), ps[k].x[1].to_f64()]).min(past([ps[j].x[0].to_f64(), ps[j].x[1].to_f64()]));
                            seen.push((d[0].hypot(d[1]) / h, f[0].hypot(f[1]) / h, wall, k, j, (d[0] - f[0]).hypot(d[1] - f[1]) / h));
                        }
                    }
                    assert!(seen.len() > ps.len(), "neighbours found: {}", seen.len());
                    let near: Vec<_> = seen.iter().filter(|q| q.2 > -0.3).collect();
                    let stat = |v: &[f64]| { let mut v = v.to_vec(); v.sort_by(f64::total_cmp); format!("least {:.3} median {:.3} most {:.3}", v[0], v[v.len() / 2], v[v.len() - 1]) };
                    println!("PAIRS all {}: distance {}; F says {}; difference {}", seen.len(), stat(&seen.iter().map(|q| q.0).collect::<Vec<_>>()), stat(&seen.iter().map(|q| q.1).collect::<Vec<_>>()), stat(&seen.iter().map(|q| q.5).collect::<Vec<_>>()));
                    println!("PAIRS on the wall {}: distance {}; F says {}; difference {}", near.len(), stat(&near.iter().map(|q| q.0).collect::<Vec<_>>()), stat(&near.iter().map(|q| q.1).collect::<Vec<_>>()), stat(&near.iter().map(|q| q.5).collect::<Vec<_>>()));
                    for (a, b) in [(1847usize, 1850usize), (956, 957), (1799, 1877)] {
                        let d = [0, 1].map(|r| ps[b].x[r].to_f64() - ps[a].x[r].to_f64());
                        let o = [0, 1].map(|r| (born[b][r] - born[a][r]) * 1e3);
                        let f = [0, 1].map(|r| (0..2).map(|c| 0.5 * (ps[a].f[r][c].to_f64() + ps[b].f[r][c].to_f64()) * o[c]).sum::<f64>());
                        println!("PAIR {a} {b}: at the start {:.3} {:.3} mm from each other, now {:.3} {:.3} ({:.3} long), their strain says {:.3} {:.3} ({:.3} long)", o[0], o[1], d[0] * 1e3, d[1] * 1e3, d[0].hypot(d[1]) * 1e3, f[0], f[1], f[0].hypot(f[1]));
                    }
                }
                // every sweep of the refused step, with and without friction and the start from the last impulses, on copies of the state
                for (label, warm, mu) in [("as it is", true, 0.03), ("no warm start", false, 0.03), ("no friction", true, 0.0)] {
                    let mut copy = w.clone();
                    if mu == 0.0 {
                        copy.set_walls_from_sdf(&walls, Fix128::ZERO).expect("walls");
                        copy.zz_field(move |x: V2| {
                            let (d, n) = field([x[0].to_f32(), x[1].to_f32()], off);
                            (Fix128::from_f32(d), [Fix128::from_f32(n[0]), Fix128::from_f32(n[1])])
                        });
                    }
                    probe::set([6.0, 400.0, 1.0, 1.0, 0.0, 0.0]);
                    probe::set_warm(warm);
                    probe::trace();
                    let got = if hold { copy.step_with_loads(&loads) } else { copy.step() };
                    let t = probe::take_trace();
                    println!("TRACE {label}: {} after {} sweeps of all rounds; per sweep: round sweep r_n r_t particle x y pushing of faces sum", if got.is_ok() { "solved" } else { "refused" }, t.len());
                    for q in &t {
                        let p = &w.particles()[q[4] as usize];
                        if q[1] < 60.0 || q[1] % 20.0 == 0.0 {
                            println!("TRACE {label}: {} {} {:.3e} {:.3e} {} {:.4} {:.4} {} {} {:.6e}", q[0], q[1], q[2], q[3], q[4], p.x[0].to_f64(), p.x[1].to_f64(), q[5], q[6], q[7]);
                        }
                    }
                }
                break 'run;
            }
            if done.is_err() && more {
                let (first, mut line) = (again == 0 || again == 10 || again == 100, Vec::new());
                for sweeps in [5.0, 10.0, 20.0, 30.0, 50.0, 100.0, 200.0, 400.0, 800.0, 1600.0, 3200.0] {
                    if !first && sweeps <= 30.0 {
                        continue;
                    }
                    // the history needs the state back: solved on a copy
                    let mut copy = if first { Some(w.clone()) } else { None };
                    probe::set([6.0, sweeps, 1.0, 1.0, 0.0, 0.0]);
                    let target = copy.as_mut().unwrap_or(&mut w);
                    let got = if hold { target.step_with_loads(&loads) } else { target.step() };
                    let (c, l) = (probe::last_corner(), probe::last());
                    line.push(format!("{sweeps}: {:.2e} cell r_n {:.1e} rounds {} faces {}{}", c[1], l[0], c[0], c[2], if got.is_ok() { " ok" } else { "" }));
                    if got.is_ok() && sweeps > 30.0 {
                        worst_sweeps = worst_sweeps.max(sweeps);
                        if !first {
                            done = got;
                            break;
                        }
                        if done.is_err() {
                            done = if hold { w.step_with_loads(&loads) } else { w.step() };
                        }
                    }
                }
                probe::set([6.0, base, 1.0, 1.0, 0.0, 0.0]);
                if first {
                    println!("PIPE {name} cell {} off {off_cells}: refused step {steps} (frame {f}, number {again}), deepest by sweeps: {}", cell * 1e3, line.join("; "));
                }
                again += 1;
            }
            if let Err(e) = done {
                refused = format!("{e:?} at frame {f}, step {steps}, deepest then {:.2e} cell", probe::last_corner()[1]);
                break 'run;
            }
            steps += 1;
            if let (Some(out), true) = (near_file.as_mut(), f >= 300) {
                // every particle within 1.5 cells of the felt wall: step, number, normal impulse over its mass (m/s), gap of its disc (cells),
                // place (mm), speed along and into the wall (m/s), what the transfer took from it (J/kg of the body, 1e-9)
                use std::io::Write;
                let (lost, mass) = (probe::last_lost(), w.mass().to_f64());
                for (k, p) in w.particles().iter().enumerate() {
                    let x = [p.x[0].to_f64(), p.x[1].to_f64()];
                    let (d, n) = narrow64::felt(x, off_cells * cell, own);
                    if d < 1.5 * cell {
                        let v = [p.v[0].to_f64(), p.v[1].to_f64()];
                        writeln!(out, "{} {k} {:.5} {:.5} {:.3} {:.3} {:.4} {:.4} {:.3}", steps, w.zz_contact()[k][0].to_f64() / p.mass.to_f64(), d / cell - radius, x[0] * 1e3, x[1] * 1e3, v[1] * n[0] - v[0] * n[1], -(v[0] * n[0] + v[1] * n[1]), lost.get(k).map_or(0.0, |q| (q[0] + q[1]) / mass * 1e9)).expect("write");
                    }
                }
            }
            if every > 0.0 && f >= 300 {
                let ps = w.particles();
                if rule == "disc" {
                    took[0] -= probe::last_corner()[5];
                    rub -= probe::last_rub();
                    for (l, (near, kind)) in probe::last_lost().iter().zip(probe::last_sorted()) {
                        if kind == 4 {
                            again_loss += l[0] + l[1];
                            again_heads += 1;
                        }
                        let i = kind % 4 + if near { 0 } else { 4 };
                        kept[i] += l[0] + l[1];
                        heads[i] += 1;
                    }
                    for (a, b) in book.iter_mut().zip(probe::last_ledger()) {
                        *a += b;
                    }
                    for (a, b) in net.iter_mut().zip(probe::last_net()) {
                        *a += b;
                    }
                    for (a, b) in lost_by.iter_mut().zip(probe::last_count()) {
                        *a += b;
                    }
                    let q = probe::last_lost();
                    took[1] += q.iter().map(|q| q[0]).sum::<f64>();
                    took[2] += q.iter().map(|q| q[1]).sum::<f64>();
                }
                // the drive's work: its force on the way each particle really went in the step
                took[3] += loads.iter().map(|(i, l)| (0..2).map(|r| l[r].to_f64() * (ps[*i].x[r] - before[*i][r]).to_f64()).sum::<f64>()).sum::<f64>();
                let since = steps - 300 * per_frame;
                let beat = (every * 60.0 * per_frame as f64).round() as usize;
                if since % beat == 0 {
                    let (mut head, mut tail, mut mean, mut speed, mut own, mut high) = (f64::MIN, f64::MAX, 0.0, 0.0, 0.0, 0.0);
                    for p in ps {
                        let (a, t) = narrow64::along([p.x[0].to_f64(), p.x[1].to_f64()]);
                        (head, tail, mean) = (f64::max(head, a), f64::min(tail, a), mean + a / count as f64);
                        speed += (p.v[0].to_f64() * t[0] + p.v[1].to_f64() * t[1]) / count as f64;
                        own += 0.5 * (p.v[0].to_f64().powi(2) + p.v[1].to_f64().powi(2)) / count as f64;
                        high += G * p.x[1].to_f64() / count as f64;
                    }
                    let mass = w.mass().to_f64();
                    println!("TIME {name} cell {} off {off_cells} sweeps {base} own {own_share} born {} plain {}: {:.2} s head {:.0} mean {:.0} tail {:.0} mm speed {speed:.3} m/s; J/kg: drive +{:.3} contact -{:.4} (friction {:.4}) to the grid -{:.4} back -{:.4}; motion {own:.4} elastic {:.4} height {high:.4}", cell * 1e3, env("BORN").is_some(), env("PLAIN").is_some(), since as f64 / (60.0 * per_frame as f64), head * 1e3, mean * 1e3, tail * 1e3, took[3] / mass, took[0] / mass, rub / mass, took[1] / mass, took[2] / mass, w.elastic_energy().to_f64() / mass);
                    println!("PART {name} cell {} off {off_cells} {:.2} s mean {:.0}: J/kg not carried to the particles, near the wall: contact {:.4} force {:.4} both {:.4} (an affine part carries {:.4} {:.4} {:.4}); elsewhere: {:.4} {:.4} {:.4} ({:.4} {:.4} {:.4}); SUM {:.4} near {:.4}; by the contacts within two cells: one begun within 3 steps {:.4} one ended within 3 {:.4} only older {:.4} none {:.4}", cell * 1e3, since as f64 / (60.0 * per_frame as f64), mean * 1e3, lost_by[0] / mass, lost_by[1] / mass, lost_by[2] / mass, lost_by[3] / mass, lost_by[4] / mass, lost_by[5] / mass, lost_by[6] / mass, lost_by[7] / mass, lost_by[8] / mass, lost_by[9] / mass, lost_by[10] / mass, lost_by[11] / mass, (lost_by[..3].iter().sum::<f64>() + lost_by[6..9].iter().sum::<f64>()) / mass, lost_by[..3].iter().sum::<f64>() / mass, net[0] / mass, net[1] / mass, net[2] / mass, net[3] / mass);
                    let (begins, lasts) = probe::lives();
                    let pick = |v: &[u32]| {
                        let mut v: Vec<u32> = v.iter().copied().filter(|&q| q > 0).collect();
                        v.sort_unstable();
                        if v.is_empty() { return "none".to_string(); }
                        let at = |q: f64| v[((v.len() as f64 * q) as usize).min(v.len() - 1)];
                        format!("{} of them, 10 % {} median {} 90 % {} most {}", v.len(), at(0.1), at(0.5), at(0.9), v[v.len() - 1])
                    };
                    let repeats: u32 = begins.iter().map(|&q| q.saturating_sub(1)).sum();
                    println!("LIVES {name} cell {} off {off_cells} {:.2} s mean {:.0} ({} steps): begins a particle: {}; all begins {}, of them repeats {repeats}; steps an ended contact lasted: {}; loss at contacts just begun {:.4}, of it where that contact had begun before {:.4} (particle-steps {:.1} % and {:.1} %)", cell * 1e3, since as f64 / (60.0 * per_frame as f64), mean * 1e3, since, pick(&begins), begins.iter().sum::<u32>(), pick(&lasts), (kept[0] + kept[4]) / mass, again_loss / mass, 100.0 * (heads[0] + heads[4]) as f64 / heads.iter().sum::<u64>().max(1) as f64, 100.0 * again_heads as f64 / heads.iter().sum::<u64>().max(1) as f64);
                    let b = book.map(|q| q / mass);
                    println!("BOOK {name} cell {} off {off_cells} {:.2} s mean {:.0}: J/kg particles' motion {:+.4}, grid's {:+.4}, not carried {:.4}, contact {:+.4}, other forces {:+.4}, of them loads and weight {:+.4}, the same by the way gone {:+.4}, elastic {:+.4}; off: 1 {:+.5} 2 {:+.5} 3 {:+.5} 4 {:+.5}", cell * 1e3, since as f64 / (60.0 * per_frame as f64), mean * 1e3, b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7], b[0] - (b[1] - b[2]), b[1] - b[3] - b[4], b[5] - b[6], b[4] - b[5] + b[7]);
                    let all: u64 = heads.iter().sum();
                    println!("OWNLOSS {name} cell {} off {off_cells} {:.2} s mean {:.0}: J/kg the transfer took, near the wall by contacts within two cells (begun, ended, only older, none): {}; elsewhere: {}; share of the particle-steps %: {}", cell * 1e3, since as f64 / (60.0 * per_frame as f64), mean * 1e3, kept[..4].iter().map(|q| format!("{:.4}", q / mass)).collect::<Vec<_>>().join(" "), kept[4..].iter().map(|q| format!("{:.4}", q / mass)).collect::<Vec<_>>().join(" "), heads.iter().map(|q| format!("{:.1}", 100.0 * *q as f64 / all.max(1) as f64)).collect::<Vec<_>>().join(" "));
                }
            }
            if rule == "disc" {
                let (s, c) = (probe::last(), probe::last_corner());
                (rn, rt, rounds, faces) = (rn.max(s[0]), rt.max(s[1]), rounds.max(c[0]), faces.max(c[2]));
                full += usize::from(c[0] >= 4.0);
            }
            let mut close = [f64::INFINITY; 2];
            for p in w.particles() {
                let x = [p.x[0].to_f64(), p.x[1].to_f64()];
                let d = past(x) + radius;
                deep32 = deep32.max(-f64::from(narrow::free_space([p.x[0].to_f32(), p.x[1].to_f32()]).0 + off) / cell);
                for k in 0..2 {
                    let r = (x[0] - corners[k][0]).hypot(x[1] - corners[k][1]) / cell;
                    close[k] = close[k].min(r);
                    if r < 2.0 {
                        at_corner[k] = at_corner[k].max(d);
                    }
                }
                if d > deep {
                    (deep, when, place) = (d, f, x);
                }
            }
            for k in 0..2 {
                near[k] = near[k].min(close[k]);
                under[k] += usize::from(close[k] < 1.0);
            }
        }
        let s: Vec<f64> = w.particles().iter().map(|p| f64::from(narrow::along([p.x[0].to_f32(), p.x[1].to_f32()]).0)).collect();
        frame_ms.push((spent - spent_before) * 1e3);
        frame_cpu.push((worked - worked_before) * 1e3);
        if env("PROFILE").is_some() && (f == 299 || f == 359) {
            let ((l, n), k) = (probe::laps(), if f == 299 { 240.0 } else { 60.0 });
            println!("PROFILE {name} cell {} off {off_cells} {}: ms a frame: particles to grid {:.2}, grid {:.2}, contact points and the wall there {:.2}, sweeps {:.2}, arrivals {:.2}, rest of the contact {:.2}, grid to particles {:.2}; a frame: {:.1} rounds, {:.0} sweeps, {:.0} face solves, {:.0} wall reads on arrival", cell * 1e3, if f == 299 { "at rest" } else { "first second of the drive" }, l[0] / k * 1e3, l[1] / k * 1e3, l[2] / k * 1e3, l[3] / k * 1e3, l[4] / k * 1e3, l[6] / k * 1e3, l[7] / k * 1e3, n[0] as f64 / k, n[1] as f64 / k, n[2] as f64 / k, n[3] as f64 / k);
        }
        went.push([s.iter().copied().fold(f64::MIN, f64::max), s.iter().sum::<f64>() / count as f64, s.iter().copied().fold(f64::MAX, f64::min)]);
        if (f + 1) % 100 == 0 {
            way.push(format!("{:.0}", went[f][1] * 1e3));
        }
    }
    if env("QUIET").is_some() {
        for (what, part) in [("at rest", &frame_ms[60..300.min(frame_ms.len())]), ("driven", &frame_ms[300.min(frame_ms.len() - 1)..600.min(frame_ms.len())]), ("the worst 60 frames from the start of the drive", &frame_ms[300.min(frame_ms.len() - 1)..360.min(frame_ms.len())])] {
            let mut v = part.to_vec();
            v.sort_by(f64::total_cmp);
            let at = |q: f64| v[((v.len() as f64 * q) as usize).min(v.len() - 1)];
            println!("FRAME {name} cell {} off {off_cells} {what}: {} frames of {per_frame} steps, ms a frame mean {:.2} median {:.2} p95 {:.2} p99 {:.2} most {:.2}", cell * 1e3, v.len(), v.iter().sum::<f64>() / v.len() as f64, at(0.5), at(0.95), at(0.99), v[v.len() - 1]);
        }
    }
    if env("QUIET").is_some() {
        for (what, part) in [("at rest", &frame_cpu[60..300.min(frame_cpu.len())]), ("driven", &frame_cpu[300.min(frame_cpu.len() - 1)..600.min(frame_cpu.len())]), ("the worst 60 frames from the start of the drive", &frame_cpu[300.min(frame_cpu.len() - 1)..360.min(frame_cpu.len())])] {
            let mut v = part.to_vec();
            v.sort_by(f64::total_cmp);
            let at = |q: f64| v[((v.len() as f64 * q) as usize).min(v.len() - 1)];
            println!("CPUFRAME {name} cell {} off {off_cells} {what}: {} frames of {per_frame} steps, ms of this thread's own time a frame mean {:.2} median {:.2} p95 {:.2} p99 {:.2} most {:.2}", cell * 1e3, v.len(), v.iter().sum::<f64>() / v.len() as f64, at(0.5), at(0.95), at(0.99), v[v.len() - 1]);
        }
    }
    // a corner is passed from the frame the head reaches its place along the pipe to the frame the tail leaves it
    let pass = |at: f64| {
        let (a, b) = (went.iter().position(|s| s[0] >= at), went.iter().position(|s| s[2] >= at));
        match (a, b) {
            (Some(a), Some(b)) if b > a => format!("head frame {a}, tail frame {b}, mean speed between {:.4} m/s", (went[b][1] - went[a][1]) * 60.0 / (b - a) as f64),
            (Some(a), _) => format!("head frame {a}, tail not past"),
            _ => "not reached".to_string(),
        }
    };
    let held = went.get(599).or(went.last()).copied().unwrap_or([0.0; 3]);
    println!(
        "PIPE {name} cell {} off {off_cells}: way at the end of the drive: head {:.1} mean {:.1} tail {:.1} mm; bend (330 mm): {}; lip (680 mm): {}",
        cell * 1e3, held[0] * 1e3, held[1] * 1e3, held[2] * 1e3, pass(0.33), pass(0.68)
    );
    println!(
        "PIPE {name} cell {} off {off_cells}: {count} particles, {steps} steps of {}, refused {}; deepest {deep:.3e} cell (frame {when}, {:.4} {:.4}); within 2 cells of the bend {:.3e}, of the lip {:.3e}; nearest centre to the bend {:.3} ({} steps under 1 cell), to the lip {:.3} ({} steps)",
        cell * 1e3, frames * per_frame, if refused.is_empty() { "0" } else { &refused }, place[0], place[1], at_corner[0], at_corner[1], near[0], under[0], near[1], under[1]
    );
    println!(
        "PIPE {name} cell {} off {off_cells}: solved again {again} times, at most {worst_sweeps} sweeps; r_n {rn:.2e} r_t {rt:.2e} m/s, rounds at most {rounds}, {full} steps with 4 or more, faces at most {faces}; {:.3} ms a step; mean way along the pipe every 100 frames, mm: {}; centre by the test's old f32 reading {deep32:?} bits {:#x}",
        cell * 1e3, spent / steps.max(1) as f64 * 1e3, way.join(" "), deep32.to_bits()
    );
}

/// How much false strain a run through the pipe leaves in the body: after the run the walls are taken away, the weight is cancelled and the
/// body is drained to rest; an elastic body without any load has no strain. PLAN=rest (never driven) | once (5 s of drive) | pulse (half a
/// second on, half off, for SECS), CELL, OFF; today's rule
#[test]
fn exposure() {
    let num = |k: &str, d: f64| env(k).map_or(d, |v| v.parse().unwrap_or_else(|e| panic!("{k}: {e}")));
    let (cell, off_cells, secs, plan) = (num("CELL", 0.01), num("OFF", 0.5), num("SECS", 60.0), env("PLAN").expect("PLAN"));
    let wave = (E / ((1.0 - NU * NU) * RHO)).sqrt();
    let per_frame = (wave * 3.0 / (cell * 60.0)).ceil() as usize;
    let dt = 1.0 / (60.0 * per_frame as f64);
    let mut w = Mpm2d::new(
        Mpm2dConfig {
            origin: [Fix128::ZERO; 2],
            cell: fx(cell),
            nodes: [(0.64 / cell).round() as usize, (1.2 / cell).round() as usize],
            gravity: [Fix128::ZERO, fx(-G)],
            dt: fx(dt),
            ground: None,
        },
        Mpm2dMaterial::new(fx(E), fx(NU), fx(RHO), Mpm2dModel::NeoHookean),
    )
    .expect("world");
    let off = (off_cells * cell) as f32;
    let walls = ClosureSdfQuery::new(
        move |x: f32, y: f32, _z: f32| narrow::free_space([x, y]).0 + off,
        move |x: f32, y: f32, _z: f32| {
            let n = narrow::free_space([x, y]).1;
            (n[0], n[1], 0.0)
        },
    );
    w.set_walls_from_sdf(&walls, fx(0.03)).expect("walls");
    let (half, centre) = ([0.06, 0.05], [0.14, 0.15]);
    w.seed(
        |x: V2| fx(((x[0].to_f64() - centre[0]).abs() - half[0]).max((x[1].to_f64() - centre[1]).abs() - half[1])),
        2,
    );
    let first: Vec<[f64; 2]> = w.particles().iter().map(|p| [p.x[0].to_f64(), p.x[1].to_f64()]).collect();
    let strain = |w: &Mpm2d| {
        w.particles()
            .iter()
            .map(|p| {
                let f = p.f.map(|r| r.map(|q| q.to_f64()));
                let g = |a: usize, b: usize| (f[0][a] * f[0][b] + f[1][a] * f[1][b] - f64::from(u8::from(a == b))) / 2.0;
                g(0, 0).abs().max(g(1, 1).abs()).max(g(0, 1).abs())
            })
            .fold(0.0f64, f64::max)
    };
    let mass = w.mass().to_f64();
    let length = narrow::length();
    let frames = match plan.as_str() {
        "rest" => 300,
        "once" => 900,
        "pulse" => 300 + (secs * 60.0) as usize,
        o => panic!("PLAN={o}"),
    };
    let (mut most, mut energy, mut pushes, mut pieces) = (0.0f64, 0.0f64, 0, (1, 1));
    for f in 0..frames {
        let hold = match plan.as_str() {
            "once" => (300..600).contains(&f),
            "pulse" => f >= 300 && (f - 300) % 60 < 30,
            _ => false,
        };
        pushes += usize::from(plan == "pulse" && f >= 300 && (f - 300) % 60 == 0);
        for _ in 0..per_frame {
            if hold {
                let loads: Vec<(usize, V2)> = w
                    .particles()
                    .iter()
                    .enumerate()
                    .filter_map(|(i, p)| {
                        let x = [p.x[0].to_f32(), p.x[1].to_f32()];
                        (narrow::along(x).0 < length).then(|| {
                            let (to, force) = (narrow::flow(x), p.mass * fx(20.0));
                            (i, [force * fx(f64::from(to[0])), force * fx(f64::from(to[1]))])
                        })
                    })
                    .collect();
                w.step_with_loads(&loads).expect("step");
            } else {
                w.step().expect("step");
            }
        }
        // in how many pieces: particles closer than `reach` cells hang together (3 cells: no grid node in common beyond that)
        let split = |reach: f64| {
            let x: Vec<[f64; 2]> = w.particles().iter().map(|p| [p.x[0].to_f64() / (reach * cell), p.x[1].to_f64() / (reach * cell)]).collect();
            let (mut left, mut sizes) = ((0..x.len()).collect::<Vec<_>>(), Vec::new());
            while let Some(a) = left.pop() {
                let (mut open, mut size) = (vec![a], 1);
                while let Some(a) = open.pop() {
                    let (near, far): (Vec<usize>, Vec<usize>) = left.iter().partition(|&&b| (x[a][0] - x[b][0]).abs() < 1.0 && (x[a][1] - x[b][1]).abs() < 1.0);
                    (left, size) = (far, size + near.len());
                    open.extend(near);
                }
                sizes.push(size);
            }
            sizes.sort_unstable();
            sizes
        };
        let (one, three) = (split(1.0), split(3.0));
        if (one.len(), three.len()) != pieces {
            pieces = (one.len(), three.len());
            let a = w.particles().iter().map(|p| f64::from(narrow::along([p.x[0].to_f32(), p.x[1].to_f32()]).0) * 1e3);
            println!("PIECES {plan} cell {} off {off_cells} frame {f}: {one:?} apart by a cell, {three:?} apart by three; the body from {:.0} to {:.0} mm along the pipe, largest strain so far {most:.2}", cell * 1e3, a.clone().fold(f64::MAX, f64::min), a.fold(f64::MIN, f64::max));
        }
        if env("TRACK").is_some() {
            let l: Vec<String> = w.particles().iter().map(|p| format!("{:.5} {:.5} {:.4} {:.4} {:.4} {:.4}", p.x[0].to_f64(), p.x[1].to_f64(), p.f[0][0].to_f64(), p.f[0][1].to_f64(), p.f[1][0].to_f64(), p.f[1][1].to_f64())).collect();
            println!("AT {f} {}", l.join(" "));
        }
        most = most.max(strain(&w));
        energy = energy.max(w.elastic_energy().to_f64() / mass);
    }
    // TRACK=1: every particle of every frame; then a body never driven, laid down where this one lies now and settled there: what a lawful one looks like
    let track = |tag: &str, f: usize, w: &Mpm2d| {
        if env("TRACK").is_some() {
            let l: Vec<String> = w.particles().iter().map(|p| format!("{:.5} {:.5} {:.4} {:.4} {:.4} {:.4}", p.x[0].to_f64(), p.x[1].to_f64(), p.f[0][0].to_f64(), p.f[0][1].to_f64(), p.f[1][0].to_f64(), p.f[1][1].to_f64())).collect();
            println!("{tag} {f} {}", l.join(" "));
        }
    };
    if env("TRACK").is_some() {
        let now: Vec<[f64; 2]> = w.particles().iter().map(|p| [p.x[0].to_f64(), p.x[1].to_f64()]).collect();
        let mean = |a: &[[f64; 2]]| [0, 1].map(|r| a.iter().map(|x| x[r]).sum::<f64>() / a.len() as f64);
        let (a, b) = (mean(&first), mean(&now));
        let (mut s, mut c) = (0.0, 0.0);
        for (p, q) in first.iter().zip(&now) {
            let (p, q) = ([p[0] - a[0], p[1] - a[1]], [q[0] - b[0], q[1] - b[1]]);
            s += p[0] * q[1] - p[1] * q[0];
            c += p[0] * q[0] + p[1] * q[1];
        }
        let h = s.hypot(c);
        let mut fresh = Mpm2d::new(*w.config(), Mpm2dMaterial::new(fx(E), fx(NU), fx(RHO), Mpm2dModel::NeoHookean)).expect("world");
        fresh.set_walls_from_sdf(&walls, fx(0.03)).expect("walls");
        for p in &first {
            let p = [p[0] - a[0], p[1] - a[1]];
            // a little higher, so that it starts outside the floor
            fresh.add_particle([fx(b[0] + (c * p[0] - s * p[1]) / h), fx(b[1] + 0.004 + (s * p[0] + c * p[1]) / h)], [Fix128::ZERO; 2], fx(cell * cell / 4.0));
        }
        println!("TURN {:.2}", s.atan2(c).to_degrees());
        for _ in 0..600 * per_frame {
            fresh.step().expect("fresh step");
        }
        track("FRESH", 0, &fresh);
    }
    let way = w.particles().iter().map(|p| f64::from(narrow::along([p.x[0].to_f32(), p.x[1].to_f32()]).0)).sum::<f64>() / first.len() as f64;
    // let go: no walls, the weight cancelled, the speeds drained, about the mean so that the body stays where it is
    w.clear_walls();
    let mut line = Vec::new();
    for k in 0..(2.0 / dt) as usize {
        let u = w.momentum().map(|q| q.to_f64() / mass);
        let keep = 40.0 * dt;
        let loads: Vec<(usize, V2)> = w
            .particles()
            .iter()
            .enumerate()
            .map(|(i, p)| {
                let m = p.mass.to_f64();
                let a = |r: usize| -((p.v[r].to_f64() - u[r]) * keep + u[r]) / dt;
                (i, [fx(m * a(0)), fx(m * (a(1) + G))])
            })
            .collect();
        w.step_with_loads(&loads).expect("free step");
        if (k + 1) % ((0.5 / dt) as usize) == 0 {
            line.push(format!("{:.3e}", strain(&w)));
        }
    }
    let now: Vec<[f64; 2]> = w.particles().iter().map(|p| [p.x[0].to_f64(), p.x[1].to_f64()]).collect();
    let mean = |a: &[[f64; 2]]| [0, 1].map(|r| a.iter().map(|x| x[r]).sum::<f64>() / a.len() as f64);
    let (a, b) = (mean(&first), mean(&now));
    let (mut s, mut c) = (0.0, 0.0);
    for (p, q) in first.iter().zip(&now) {
        let (p, q) = ([p[0] - a[0], p[1] - a[1]], [q[0] - b[0], q[1] - b[1]]);
        s += p[0] * q[1] - p[1] * q[0];
        c += p[0] * q[0] + p[1] * q[1];
    }
    let h = s.hypot(c);
    let off_by: Vec<f64> = first
        .iter()
        .zip(&now)
        .map(|(p, q)| {
            let p = [p[0] - a[0], p[1] - a[1]];
            let r = [(c * p[0] - s * p[1]) / h, (s * p[0] + c * p[1]) / h];
            (q[0] - b[0] - r[0]).hypot(q[1] - b[1] - r[1]) * 1e3
        })
        .collect();
    if env("DUMP").is_some() {
        for (p, q) in first.iter().zip(&now) {
            let d = [q[0] - b[0], q[1] - b[1]];
            println!("SHAPE {:.6} {:.6} {:.6} {:.6}", (p[0] - a[0]) * 1e3, (p[1] - a[1]) * 1e3, (c * d[0] + s * d[1]) / h * 1e3, (c * d[1] - s * d[0]) / h * 1e3);
        }
    }
    println!(
        "EXPOSE {plan} cell {} off {off_cells}: {frames} frames, {pushes} pushes, mean way {:.0} mm; largest strain in the run {most:.3}, largest elastic energy {energy:.4} J/kg; let go: strain at 0.5 1 1.5 2 s {}, energy {:.3e} J/kg ({:.2} %), shape off by at most {:.3} mm, rms {:.3} mm, turned {:.1} deg",
        cell * 1e3,
        way * 1e3,
        line.join(" "),
        w.elastic_energy().to_f64() / mass,
        100.0 * w.elastic_energy().to_f64() / mass / energy,
        off_by.iter().copied().fold(0.0, f64::max),
        (off_by.iter().map(|q| q * q).sum::<f64>() / off_by.len() as f64).sqrt(),
        s.atan2(c).to_degrees()
    );
}
