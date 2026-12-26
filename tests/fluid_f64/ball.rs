//! Numbers with an error bound, for one step of the fluid worked out again from its equations.
//!
//! A [`Ball`] is a value and a radius: every way of rounding that is counted here gives a number inside. An
//! operation carries the radii of its arguments on and adds its own rounding: `REL` of the result for the 64-bit
//! floating-point step, `ABS` for the fixed-point one, whose products are rounded to the nearest and whose quotients
//! and roots are cut on the grid of `2^-64`. `REL` is eight roundings and `ABS` four, since a step may split into more
//! operations what is one here.

pub const U: f64 = f64::EPSILON / 2.0;
const REL: f64 = 8.0 * U;
/// one unit of the fixed-point grid
pub const GRID: f64 = 5.421_010_862_427_522e-20;
const ABS: f64 = 4.0 * GRID;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Ball {
    pub v: f64,
    pub r: f64,
}

fn made(v: f64, r: f64) -> Ball {
    Ball {
        v,
        r: (r + REL * v.abs() + ABS) * (1.0 + 1e-9),
    }
}

impl Ball {
    pub const ZERO: Self = Self { v: 0.0, r: 0.0 };

    /// a number both steps have without an error
    pub const fn exact(v: f64) -> Self {
        Self { v, r: 0.0 }
    }
    pub const fn around(v: f64, r: f64) -> Self {
        Self { v, r }
    }
    /// the largest size a number inside can have
    pub fn most(self) -> f64 {
        self.v.abs() + self.r
    }
    pub fn holds(self, x: f64) -> bool {
        (x - self.v).abs() <= self.r
    }
    pub fn plus(self, b: Self) -> Self {
        made(self.v + b.v, self.r + b.r)
    }
    pub fn less(self, b: Self) -> Self {
        made(self.v - b.v, self.r + b.r)
    }
    pub fn times(self, b: Self) -> Self {
        made(
            self.v * b.v,
            self.v.abs() * b.r + b.v.abs() * self.r + self.r * b.r,
        )
    }
    /// `None` when the divisor may be zero
    pub fn over(self, b: Self) -> Option<Self> {
        let least = b.v.abs() - b.r;
        if least <= 0.0 {
            return None;
        }
        let q = self.v / b.v;
        Some(made(q, (self.r + q.abs() * b.r) / least))
    }
    /// `None` when the number may be zero or less
    pub fn root(self) -> Option<Self> {
        if self.v - self.r <= 0.0 {
            return None;
        }
        let s = self.v.sqrt();
        // `s - sqrt(v - r)`, written so that nothing cancels
        Some(made(s, self.r / (s + (self.v - self.r).sqrt())))
    }
    /// `max(x, 0)`: joins without a jump, so the radius stays
    pub fn not_below_zero(self) -> Self {
        Self {
            v: if self.v > 0.0 { self.v } else { 0.0 },
            r: self.r,
        }
    }
}

/// A sum in any order: a partial sum is never larger than the sum of the sizes
#[derive(Clone, Copy, Debug, Default)]
pub struct Sum {
    v: f64,
    r: f64,
    sizes: f64,
    terms: f64,
}

impl Sum {
    pub fn add(&mut self, b: Ball) {
        self.v += b.v;
        self.r += b.r;
        self.sizes += b.most();
        self.terms += 1.0;
    }
    pub fn less(&mut self, b: Ball) {
        self.add(Ball { v: -b.v, r: b.r });
    }
    pub fn total(self) -> Ball {
        // twice the terms: this sum rounds as often as the step's
        made(self.v, self.r + 2.0 * self.terms * U * self.sizes)
    }
    /// the sum of the sizes of the terms, for the caps
    pub fn sizes(self) -> f64 {
        self.sizes
    }
}
