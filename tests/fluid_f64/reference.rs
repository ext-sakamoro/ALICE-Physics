//! One step of the fluid from the equations in the MODEL of the module `fluid`, over all pairs, without a list or a
//! grid, with an error bound for every number (see `ball`): a block on one level floor without friction, one substep
//! of 1/60 s, four passes. Heights are counted from the floor.
//!
//! oracle: Macklin & Mueller 2013 (density constraint, XSPH viscosity), Becker & Teschner 2007 (cohesion), Koschier &
//! Bender 2017 (density map), each written from the paper's sum. Nothing of the engine is called.

use super::ball::{Ball, Sum, GRID, U};
use std::cell::Cell;

pub type V = [f64; 3];
type B = [Ball; 3];

pub const SPACING: f64 = 0.053;
pub const KERNEL: f64 = 0.106;
pub const REST: f64 = 1000.0;
pub const PASSES: usize = 4;
pub const PER_SECOND: f64 = 60.0;
/// By how much of its size the density kernel's constant of the fixed-point step lies below the true one: `h^9` is
/// `1.7e-9`, of which the grid of `2^-64` keeps ten digits. Worked out in whole numbers from the crate's rounding
const DENSITY_CONSTANT: f64 = 7.976e-12;
/// What this file's own doubles may be off by from the number the step reads, each worked out from the exact values of
/// both sides (whole numbers for the fixed-point one), as a part of the number. The density and the slope constant are
/// made from the same literals in the same order as in the step in doubles, so there they are the same bits.
const DENSITY_CONSTANT_ERROR: [f64; 2] = [6.5e-16, 0.0];
const SLOPE_CONSTANT_ERROR: [f64; 2] = [2.0e-16, 0.0];
const MASS_ERROR: f64 = 9.5e-16;
const SOFTENING_ERROR: f64 = 1.5e-15;
/// `1 / rest density`, one step and the steps a second: the fixed-point step cuts its quotients
const PER_REST_ERROR: f64 = 5.5e-20;
const DT_ERROR: f64 = 2.2e-19;
const PER_DT_ERROR: f64 = 5.3e-17;
/// Half a unit of a 32-bit number: the fixed-point step reads the depth of a centre as one
const DEPTH: f64 = 1.0 / 16_777_216.0;

thread_local! {
    /// whether the allowances stand as they were set by hand before they were derived, to show what the change does
    static BY_HAND: Cell<bool> = const { Cell::new(false) };
}

/// Works `of` out with the allowances that were set by hand
pub fn by_hand<T>(of: impl FnOnce() -> T) -> T {
    BY_HAND.set(true);
    let out = of();
    BY_HAND.set(false);
    out
}

fn allow(derived: f64, hand: f64) -> f64 {
    if BY_HAND.get() {
        hand
    } else {
        derived
    }
}

/// What a scene may choose
#[derive(Clone, Copy, Debug)]
pub struct Settings {
    pub gravity: f64,
    pub viscosity: f64,
    pub cohesion: f64,
    /// softening of the constraint, relative to the rest lattice's sum of squared gradients
    pub softening: f64,
    /// how high the floor stands (m). Doubles near it have fewer digits left for the distance from it
    pub height: f64,
    /// whether that height is written into the field's formula: the fixed-point step then reads the height of a centre
    /// as a 32-bit number before it takes the distance
    pub in_field: bool,
}

/// Whose numbers the step is worked out with. The method is the same; the two differ in one constant and in how the
/// depth of a centre under the floor is read
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Law {
    /// the step in fixed point
    Fixed,
    /// the step in doubles
    Doubles,
}

/// What one step must give
#[derive(Clone, Debug)]
pub struct Expected {
    pub places: Vec<B>,
    pub speeds: Vec<B>,
    /// what the floor gave the body, N s
    pub given: B,
    /// pairs nearer than the kernel in each pass, then those that viscosity and cohesion read: the fewest and the most
    pub pairs: [[usize; 2]; PASSES + 1],
    pub sizes: Sizes,
    /// the deepest centre before the contact
    pub deepest: f64,
    /// the deepest centre whose density was read
    pub lowest: f64,
}

/// The largest sizes of a step, on any axis, which the bound of its momentum is a formula in
#[derive(Clone, Copy, Debug, Default)]
pub struct Sizes {
    /// a place (m): after the speeds were added and after every pass, before a centre is stopped at the floor
    pub place: f64,
    /// a speed (m/s): after the weight, before the stop and at the end
    pub speed: f64,
    /// the sum of the sizes of one particle's pair corrections in a pass (m), summed over the passes
    pub corrections: f64,
    /// the floor's correction of one particle in a pass (m), summed over the passes
    pub push: f64,
    /// the sum of the sizes of one particle's viscosity and cohesion terms (m/s)
    pub bonds: f64,
}

impl Sizes {
    /// By how much the change of `n` particles' mean speed may miss the weight and what the floor gave: on a level
    /// axis and upright. Every rounding of a step, counted in the sizes that the step had; one substep of 1/60 s, four
    /// passes
    pub fn momentum(&self, n: usize) -> [f64; 2] {
        let n = n as f64;
        let level = 7.0 * self.speed
            + 300.0 * self.place
            + 60.0 * (n + 2.0) * self.corrections
            + (n - 1.0) * self.bonds;
        let upright =
            240.0 * n * self.push + n * self.speed + 6.0 * (60.0 * self.push + self.speed);
        // the sizes are rounded themselves
        [level, level + upright].map(|b| b * U * 1.000_001)
    }
}

fn ball(x: f64) -> Ball {
    Ball::exact(x)
}

/// `315 / (64 pi h^9)` and `45 / (pi h^6)`
fn constants(law: Law) -> (Ball, Ball) {
    let h3 = KERNEL * KERNEL * KERNEL;
    let pi = std::f64::consts::PI;
    let w = 315.0 / (64.0 * pi * h3 * h3 * h3);
    let g = 45.0 / (pi * h3 * h3);
    let (w, of) = match law {
        Law::Fixed => (w * (1.0 - DENSITY_CONSTANT), 0),
        Law::Doubles => (w, 1),
    };
    (
        Ball::around(w, w * allow(DENSITY_CONSTANT_ERROR[of], 1e-14)),
        Ball::around(g, g * allow(SLOPE_CONSTANT_ERROR[of], 1e-14)),
    )
}

/// The mass at which a cubic lattice of `SPACING` has the rest density: the origin and the neighbours that stand
/// nearer than the kernel (`SPACING` is half of it, so the shells 1, 2 and 3). The crate works it out in fixed point
/// and both steps take it from there
pub fn mass() -> f64 {
    let q = |n: f64| {
        let d = KERNEL * KERNEL - n * SPACING * SPACING;
        d * d * d
    };
    let sum = q(0.0) + 6.0 * q(1.0) + 12.0 * q(2.0) + 8.0 * q(3.0);
    REST / (constants(Law::Fixed).0.v * sum)
}

/// The rest lattice's sum of squared gradients
pub fn lattice_squares() -> f64 {
    let slope = |n: f64| {
        let e = KERNEL - n.sqrt() * SPACING;
        constants(Law::Fixed).1.v * e * e * mass() / REST
    };
    [(6.0, 1.0), (12.0, 2.0), (8.0, 3.0)]
        .iter()
        .map(|&(count, n)| count * slope(n) * slope(n))
        .sum()
}

/// The floor's density and its slope upward at the heights `(k - LOW) * step`: the crate's map is worked out in fixed
/// point and both steps read it
#[derive(Clone)]
pub struct Floor {
    /// density and slope, each with what the roundings of the crate's sum may make of it
    pub rows: Vec<[Ball; 2]>,
}

/// nodes to a spacing, and how many of them the column stands below and above the floor: one kernel radius, which is
/// two spacings
pub const NODES: i64 = 4;
pub const LOW: i64 = 2 * NODES;
pub const HIGH: i64 = 2 * NODES;

impl Floor {
    /// The integral of the kernel over the half space below 0, on the nodes of the map: the share of solid is 1
    /// below, 1/2 at and 0 above the floor.
    ///
    /// **The allowance.** Every operation of the crate's sum is done here in its order with numbers that carry their
    /// roundings ([`Ball`]): the step (cut twice), the three squares, the root, the kernel's constant times each factor,
    /// the cell's mass, the direction, and the sum over about 2,000 nodes. `ABS` stands for the grid of the map's fixed
    /// point, `REL` and [`Sum::total`] for the roundings of this sum itself; every rounding is taken at its worst and
    /// none against another. So a node's radius is what the crate's number can be off by. Until this was worked out one
    /// number set by hand stood here for all nodes, 1e-13 of the sizes `REST` and `1.5 REST / KERNEL`: less than this
    /// at the deep nodes, where most terms are added, and more from three nodes above the floor on.
    ///
    /// The nodes at exactly 8 steps are inside the crate's support, since its 8 steps are 7 units of 2^-64 shorter than
    /// its radius. Their terms are products with 1e-18 squared or cubed and come out as 0 on its grid.
    pub fn new() -> Self {
        let step = SPACING / NODES as f64;
        // the spacing and its quarter are cut on the grid, the f64 here is rounded once
        let step = Ball::around(step, step * 2.0 * U + 2.0 * GRID);
        let h = Ball::around(KERNEL, KERNEL * U + GRID);
        let k = 2 * NODES;
        let (w, g) = constants(Law::Fixed);
        let dv = step.times(step).times(step).times(ball(REST));
        // the sums over one level of nodes, by how far it stands below the asking height
        let level: Vec<[Ball; 2]> = (-k..=k)
            .map(|b| {
                let mut sum = [Sum::default(); 2];
                for a in -k..=k {
                    for c in -k..=k {
                        let n = a * a + b * b + c * c;
                        if n >= k * k {
                            continue;
                        }
                        // whole steps are exact on the grid, their radius grows with them
                        let off = [a, b, c].map(|m| {
                            let m = m as f64;
                            Ball::around(step.v * m, (step.r + step.v * U) * m.abs())
                        });
                        let [x, y, z] = off.map(|o| o.times(o));
                        let squared = x.plus(y).plus(z);
                        let d = h.times(h).less(squared);
                        sum[0].add(w.times(d).times(d).times(d).times(dv));
                        if let Some(r) = squared.root() {
                            let e = h.less(r);
                            let up = off[1].over(r).expect("a node beside the middle");
                            sum[1].less(up.times(g.times(e).times(e).times(dv)));
                        }
                    }
                }
                sum.map(Sum::total)
            })
            .collect();
        let rows = (-LOW..=HIGH)
            .map(|at| {
                let mut row = [Sum::default(); 2];
                for b in -k..=k {
                    let solid = match (at - b).signum() {
                        -1 => 1.0,
                        0 => 0.5,
                        _ => continue,
                    };
                    for (to, of) in row.iter_mut().zip(level[(b + k) as usize]) {
                        // half of a number is exact but for the last place of the grid
                        to.add(Ball::around(solid * of.v, solid * of.r + GRID));
                    }
                }
                row.map(Sum::total)
            })
            .collect();
        Self { rows }
    }

    /// The same column with the allowance as it was set by hand, 1e-13 of two sizes at every node, to show what the
    /// derived one changes
    pub fn rows_by_hand(&self) -> Self {
        let size = [REST, 1.5 * REST / KERNEL];
        let rows = self
            .rows
            .iter()
            .map(|row| [0, 1].map(|c| Ball::around(row[c].v, size[c] * 1e-13)))
            .collect();
        Self { rows }
    }

    /// Density and slope at a height, between the two nodes beside it. Deeper than the kernel radius the whole kernel
    /// lies in the floor and both stay as they are, so below the lowest node the lowest is read; from the kernel radius
    /// over the floor on both are 0
    pub fn read(&self, y: Ball) -> [Ball; 2] {
        let step = SPACING / NODES as f64;
        let f = y.v / step + LOW as f64;
        // this quotient and its sum: 2 U (|f| + 8) and U |f|; the step's: its lowest node, spacing, inverse, difference
        // and product, 4 U |f| + 8 U
        let r = y.r / step + allow(U * (24.0 + 7.0 * f.abs()), 1e-14 * (1.0 + f.abs()));
        let f = f.max(0.0);
        let last = self.rows.len() - 1;
        if f - r >= last as f64 {
            return [Ball::ZERO; 2];
        }
        let row = |k: usize| self.rows.get(k).copied().unwrap_or([Ball::ZERO; 2]);
        let k = f as usize;
        let t = f - k as f64;
        [0, 1].map(|c| {
            let v = row(k)[c]
                .times(ball(1.0 - t))
                .plus(row(k + 1)[c].times(ball(t)));
            // the steepest of the three pieces the height may stand on
            let steep = (k.max(1) - 1..=k + 1)
                .map(|k| (row(k + 1)[c].v - row(k)[c].v).abs())
                .fold(0.0, f64::max);
            Ball::around(v.v, v.r + steep * r)
        })
    }
}

fn apart(a: B, b: B) -> (B, Ball) {
    let d = [0, 1, 2].map(|c| a[c].less(b[c]));
    let s = d.map(|c| c.times(c));
    (d, s[0].plus(s[1]).plus(s[2]))
}

/// `None` for a pair beyond the kernel for certain, else whether it is inside for certain
fn near(d2: Ball) -> Option<bool> {
    let h2 = KERNEL * KERNEL;
    // the square is off by half a unit, its product and the sum beside it are rounded once each
    let edge = allow(4.0 * U, 1e-15);
    (d2.v - d2.r < h2 * (1.0 + edge)).then_some(d2.v + d2.r < h2 * (1.0 - edge))
}

fn top(size: &mut f64, v: V) {
    *size = v.iter().fold(*size, |a, v| a.max(*v));
}

/// One step from `places` and `speeds`. An `Err` says why the state cannot be judged.
#[allow(clippy::too_many_lines)]
pub fn step(
    law: Law,
    places: &[V],
    speeds: &[V],
    of: &Settings,
    floor: &Floor,
) -> Result<Expected, String> {
    let n = places.len();
    let (w, g) = constants(law);
    let h = ball(KERNEL);
    let h2 = h.times(h);
    let m = Ball::around(mass(), mass() * allow(MASS_ERROR, 2e-14));
    let per_rest = Ball::around(1.0 / REST, allow(PER_REST_ERROR, 1e-18));
    let vol = m.times(per_rest);
    let dt = Ball::around(1.0 / PER_SECOND, allow(DT_ERROR, 1e-17));
    let mut pairs = [[0; 2]; PASSES + 1];
    let mut sizes = Sizes::default();
    let mut lowest = 0.0_f64;
    let mut given = Sum::default();

    let kernel = |d2: Ball| {
        let d = h2.less(d2).not_below_zero();
        w.times(d).times(d).times(d)
    };
    let soft = of.softening * lattice_squares();
    let soft = Ball::around(soft, soft * allow(SOFTENING_ERROR, 1e-13));

    // what a height costs: in doubles four roundings of a place near it wherever one is made or read
    let high = match law {
        Law::Doubles => 4.0 * U * of.height,
        Law::Fixed => 0.0,
    };
    let lifted = |p: &mut B| p[1].r += high;
    let begin: Vec<B> = places
        .iter()
        .map(|p| [p[0], p[1] - of.height, p[2]].map(ball))
        .collect();
    let mut v: Vec<B> = speeds.iter().map(|p| p.map(ball)).collect();
    let fall = ball(of.gravity).times(dt);
    for v in &mut v {
        v[1] = v[1].plus(fall);
        top(&mut sizes.speed, v.map(Ball::most));
    }
    let mut p: Vec<B> = begin
        .iter()
        .zip(&v)
        .map(|(x, v)| [0, 1, 2].map(|c| x[c].plus(v[c].times(dt))))
        .collect();
    p.iter_mut().for_each(lifted);
    for p in &p {
        top(&mut sizes.place, p.map(Ball::most));
    }

    for pass in pairs.iter_mut().take(PASSES) {
        // of every particle: the partners of this pass, with the direction times the kernel's slope
        let mut list: Vec<Vec<(usize, B)>> = vec![Vec::new(); n];
        let mut density = vec![Sum::default(); n];
        let mut squares = vec![Sum::default(); n];
        let mut slope = vec![[Sum::default(); 3]; n];
        for i in 0..n {
            density[i].add(m.times(kernel(Ball::ZERO)));
            for j in 0..i {
                let (d, d2) = apart(p[i], p[j]);
                let Some(sure) = near(d2) else { continue };
                pass[0] += usize::from(sure);
                pass[1] += 1;
                let of = m.times(kernel(d2));
                density[i].add(of);
                density[j].add(of);
                if d2 == Ball::ZERO || (places[i] == places[j] && speeds[i] == speeds[j]) {
                    continue;
                }
                let r = d2.root().ok_or("two centres that may stand on one place")?;
                let e = h.less(r).not_below_zero();
                let s = Ball::ZERO.less(g.times(e).times(e));
                let mut of = [Ball::ZERO; 3];
                for c in 0..3 {
                    of[c] = d[c].over(r).ok_or("no divisor")?.times(s);
                    let part = of[c].times(vol);
                    slope[i][c].add(part);
                    slope[j][c].less(part);
                }
                let part = s.times(vol);
                let part = part.times(part);
                squares[i].add(part);
                squares[j].add(part);
                list[i].push((j, of));
                list[j].push((i, of.map(|c| Ball { v: -c.v, r: c.r })));
            }
        }
        let mut lambda = vec![Ball::ZERO; n];
        let mut floors = vec![Ball::ZERO; n];
        for i in 0..n {
            let [rho, up] = floor.read(p[i][1]);
            lowest = lowest.max(-p[i][1].v);
            density[i].add(rho);
            floors[i] = up.times(per_rest);
            slope[i][1].add(floors[i]);
            for sum in slope[i] {
                let of = sum.total();
                squares[i].add(of.times(of));
            }
            let over = density[i].total().times(per_rest);
            let over = over.less(ball(1.0)).not_below_zero();
            let under = squares[i].total();
            lambda[i] = if under.v == 0.0 {
                Ball::ZERO
            } else {
                Ball::ZERO
                    .less(over)
                    .over(under.plus(soft))
                    .ok_or("no divisor")?
            };
        }
        let (mut corrections, mut push) = (0.0, 0.0);
        for i in 0..n {
            let mut sum = [Sum::default(); 3];
            for &(j, of) in &list[i] {
                let both = lambda[i].plus(lambda[j]);
                for c in 0..3 {
                    sum[c].add(of[c].times(both));
                }
            }
            let lift = floors[i].times(lambda[i]);
            given.add(lift);
            top(&mut corrections, sum.map(|s| s.sizes() * vol.most()));
            top(&mut push, [0.0, lift.most(), 0.0]);
            for c in 0..3 {
                p[i][c] = p[i][c].plus(sum[c].total().times(vol));
            }
            p[i][1] = p[i][1].plus(lift);
            lifted(&mut p[i]);
            top(&mut sizes.place, p[i].map(Ball::most));
        }
        sizes.corrections += corrections;
        sizes.push += push;
    }

    let per_dt = Ball::around(PER_SECOND, allow(PER_DT_ERROR, 1e-14));
    let mut stopped = Sum::default();
    let mut deepest = 0.0_f64;
    for i in 0..n {
        v[i] = [0, 1, 2].map(|c| p[i][c].less(begin[i][c]).times(per_dt));
        top(&mut sizes.speed, v[i].map(Ball::most));
        let y = p[i][1];
        // half a 32-bit unit of the height, by which the fixed-point step may see a centre beside its place
        let unseen = if law == Law::Fixed && of.in_field {
            (of.height + y.most()) * DEPTH
        } else {
            0.0
        };
        if y.v.abs() <= y.r + unseen {
            return Err(format!(
                "centre {i} is {:e} m from the floor before the contact and its bound is {:e}",
                y.v, y.r
            ));
        }
        if y.v < 0.0 {
            stopped.less(v[i][1]);
            deepest = deepest.max(-y.v);
            let off = match law {
                // the depth goes through a double whose fraction lies just under 1 (off by 2^-54) into a 32-bit number,
                // and back onto the grid by one cut and one product
                Law::Fixed => {
                    unseen
                        + allow(
                            y.most() * DEPTH + U / 2.0 + GRID * 2.0,
                            y.most() * DEPTH * 1.001 + GRID * 4.0,
                        )
                }
                Law::Doubles => 0.0,
            };
            p[i][1] = Ball::around(0.0, off);
            v[i][1] = Ball::ZERO;
        }
    }

    // viscosity and cohesion, both from the places the contact left
    let thick = ball(of.viscosity).times(vol);
    let tight = ball(of.cohesion).times(dt).times(vol);
    let mut change = vec![[[Sum::default(); 3]; 2]; n];
    for i in 0..n {
        for j in 0..i {
            let (d, d2) = apart(p[i], p[j]);
            let Some(sure) = near(d2) else { continue };
            pairs[PASSES][0] += usize::from(sure);
            pairs[PASSES][1] += 1;
            let of = kernel(d2);
            for c in 0..3 {
                let part = v[j][c].less(v[i][c]).times(of);
                change[i][0][c].add(part);
                change[j][0][c].less(part);
            }
            if d2 == Ball::ZERO || (places[i] == places[j] && speeds[i] == speeds[j]) {
                continue;
            }
            let r = d2.root().ok_or("two centres that may stand on one place")?;
            for c in 0..3 {
                let part = d[c].over(r).ok_or("no divisor")?.times(of);
                change[i][1][c].less(part);
                change[j][1][c].add(part);
            }
        }
    }
    for (v, [thick_sum, tight_sum]) in v.iter_mut().zip(&change) {
        let mut all = [0.0; 3];
        for c in 0..3 {
            all[c] = thick_sum[c].sizes() * thick.most() + tight_sum[c].sizes() * tight.most();
            let more = thick_sum[c].total().times(thick);
            v[c] = v[c].plus(more).plus(tight_sum[c].total().times(tight));
        }
        top(&mut sizes.bonds, all);
        top(&mut sizes.speed, v.map(Ball::most));
    }
    let up = given.total().times(m).times(per_dt);
    Ok(Expected {
        places: p,
        speeds: v,
        given: [Ball::ZERO, up.plus(stopped.total().times(m)), Ball::ZERO],
        pairs,
        sizes,
        deepest,
        lowest,
    })
}

/// How far apart the places (`true`) or the speeds of the two laws may end after one step from the same state, for
/// every particle and axis: the distance of the two middles and both radii
pub fn between(a: &Expected, b: &Expected, places: bool) -> Vec<V> {
    let of = |e: &Expected| {
        if places {
            e.places.clone()
        } else {
            e.speeds.clone()
        }
    };
    of(a)
        .iter()
        .zip(of(b))
        .map(|(a, b)| [0, 1, 2].map(|c| (a[c].v - b[c].v).abs() + a[c].r + b[c].r))
        .collect()
}
