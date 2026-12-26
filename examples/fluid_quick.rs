//! One whole step of the fluid in 64-bit and in 32-bit floating point beside the crate's step in fixed point: the
//! same method for a block of particles on one flat floor without friction, from recorded steps.
//!
//! Only `+ - * /` and the square root are used, which are rounded alike on every target. The pairs are always taken in
//! the order of their two numbers and those farther than the kernel are left out before any sum, so the bits do not
//! depend on when the list of near pairs was made.
//!
//! Arguments: the recording. Prints how far one step, and a run, get from the fixed-point ones, the time of both on
//! the same machine, the time of each part, and a digest of the ends.
use alice_physics_core::fluid::{Fluid, FluidConfig, FrictionCoefficient};
use alice_physics_core::math::{Fix128, QuatFix, Vec3Fix};
use alice_physics_core::sdf_collider::{ClosureSdf, SdfCollider};
use alice_physics_core::tally::{WAY, WORK};
use std::sync::atomic::Ordering::Relaxed;
use std::time::Instant;

const N: usize = 250;
const HEAD: usize = 8 + 8 * WORK.len();
const STATE: usize = N * 96;
const ROW: usize = HEAD + STATE + 8;
const PARTS: [&str; 9] = [
    "list",
    "filter",
    "pairs",
    "scatter",
    "floor",
    "lambda",
    "corrections",
    "after",
    "bonds",
];

/// The scene's numbers, in doubles
struct Scene {
    h: f64,
    mass: f64,
    rho: f64,
    floor: f64,
    viscosity: f64,
    tension: f64,
    pull: f64,
    lo: [f64; 3],
    inv: f64,
    dims: [usize; 3],
    nodes: Vec<[f64; 4]>,
}

macro_rules! quick {
    ($name:ident, $t:ident) => {
        mod $name {
            use super::{Scene, N, PARTS};
            use std::time::Instant;
            type V = [Vec<$t>; 3];

            /// what does not change
            pub struct Law {
                h: $t,
                h_sq: $t,
                reach_sq: $t,
                still_sq: $t,
                w: $t,
                g: $t,
                mass: $t,
                vol: $t,
                per_rho: $t,
                own: $t,
                floor: $t,
                viscosity: $t,
                tension: $t,
                fall: $t,
                dt: $t,
                per_dt: $t,
                lo: [$t; 3],
                inv: $t,
                dims: [usize; 3],
                nodes: Vec<[$t; 4]>,
            }

            impl Law {
                pub fn new(s: &Scene) -> Self {
                    let (h, pi) = (s.h, std::f64::consts::PI);
                    let h3 = h * h * h;
                    let w = 315.0 / (64.0 * pi * h3 * h3 * h3);
                    let margin = 0.2 * h;
                    let dt = 1.0 / 60.0;
                    Self {
                        h: h as $t,
                        h_sq: (h * h) as $t,
                        reach_sq: ((h + margin) * (h + margin)) as $t,
                        still_sq: (margin * margin * 0.25 * 0.98) as $t,
                        w: w as $t,
                        g: (-45.0 / (pi * h3 * h3)) as $t,
                        mass: s.mass as $t,
                        vol: (s.mass / s.rho) as $t,
                        per_rho: (1.0 / s.rho) as $t,
                        own: (s.mass * w * h3 * h3) as $t,
                        floor: s.floor as $t,
                        viscosity: (s.viscosity * s.mass / s.rho) as $t,
                        tension: (s.tension * dt * s.mass / s.rho) as $t,
                        fall: (s.pull * dt) as $t,
                        dt: dt as $t,
                        per_dt: 60.0,
                        lo: s.lo.map(|c| c as $t),
                        inv: s.inv as $t,
                        dims: s.dims,
                        nodes: s.nodes.iter().map(|n| n.map(|c| c as $t)).collect(),
                    }
                }

                /// `[rho, grad]` of the floor at a point, 0 outside the map
                fn floor_at(&self, p: [$t; 3]) -> [$t; 4] {
                    let mut at = [0usize; 3];
                    let mut t = [0.0; 3];
                    for a in 0..3 {
                        let f = (p[a] - self.lo[a]) * self.inv;
                        if !(f >= 0.0 && f <= (self.dims[a] - 1) as $t) {
                            return [0.0; 4];
                        }
                        at[a] = (f as usize).min(self.dims[a] - 2);
                        t[a] = f - at[a] as $t;
                    }
                    let mut out = [0.0; 4];
                    for corner in 0..8usize {
                        let d = [corner >> 2, (corner >> 1) & 1, corner & 1];
                        let mut w = 1.0;
                        for a in 0..3 {
                            w *= if d[a] == 1 { t[a] } else { 1.0 - t[a] };
                        }
                        let k = ((at[0] + d[0]) * self.dims[1] + at[1] + d[1]) * self.dims[2]
                            + at[2]
                            + d[2];
                        let node = &self.nodes[k];
                        for c in 0..4 {
                            out[c] += node[c] * w;
                        }
                    }
                    out
                }
            }

            /// the state and the room the step works in
            pub struct Body {
                pub x: V,
                pub v: V,
                p: V,
                listed: V,
                list: Vec<(u32, u32)>,
                lists: usize,
                i: Vec<u32>,
                j: Vec<u32>,
                d: V,
                r2: Vec<$t>,
                w: Vec<$t>,
                k: Vec<$t>,
                s: Vec<$t>,
                pub density: Vec<$t>,
                square: Vec<$t>,
                lambda: Vec<$t>,
                slope: V,
                push: V,
                change: V,
                pub spent: [f64; PARTS.len()],
                pub pairs: usize,
                before: V,
                /// ordered pairs in reach that the cells do not give, in this step
                pub missed: usize,
                pub bonds: usize,
            }

            struct Clock<const ON: bool>(Option<Instant>);
            impl<const ON: bool> Clock<ON> {
                fn new() -> Self {
                    Self(ON.then(Instant::now))
                }
                fn part(&mut self, spent: &mut [f64; PARTS.len()], part: usize) {
                    if ON {
                        let now = Instant::now();
                        spent[part] += (now - self.0.expect("on")).as_nanos() as f64 / 1e6;
                        self.0 = Some(now);
                    }
                }
            }

            fn room() -> V {
                [vec![0.0; N], vec![0.0; N], vec![0.0; N]]
            }

            impl Body {
                pub fn new() -> Self {
                    Self {
                        x: room(),
                        v: room(),
                        p: room(),
                        listed: [vec![1e9; N], vec![1e9; N], vec![1e9; N]],
                        list: Vec::new(),
                        lists: 0,
                        i: Vec::new(),
                        j: Vec::new(),
                        d: [Vec::new(), Vec::new(), Vec::new()],
                        r2: Vec::new(),
                        w: Vec::new(),
                        k: Vec::new(),
                        s: Vec::new(),
                        density: vec![0.0; N],
                        square: vec![0.0; N],
                        lambda: vec![0.0; N],
                        slope: room(),
                        push: room(),
                        change: room(),
                        spent: [0.0; PARTS.len()],
                        pairs: 0,
                        before: room(),
                        missed: 0,
                        bonds: 0,
                    }
                }

                pub fn set(&mut self, x: &[[f64; 3]], v: &[[f64; 3]]) {
                    for i in 0..N {
                        for a in 0..3 {
                            self.x[a][i] = x[i][a] as $t;
                            self.v[a][i] = v[i][a] as $t;
                        }
                    }
                }

                pub fn places(&self) -> Vec<[f64; 3]> {
                    (0..N)
                        .map(|i| [0, 1, 2].map(|a| f64::from(self.x[a][i])))
                        .collect()
                }

                pub fn lists(&self) -> usize {
                    self.lists
                }

                /// the list of pairs nearer than the kernel and a margin, made again when a particle
                /// has moved more than half the margin
                fn near(&mut self, law: &Law) {
                    let p = &self.p;
                    let moved = (0..N).any(|i| {
                        let d = [0, 1, 2].map(|a| p[a][i] - self.listed[a][i]);
                        !(d[0] * d[0] + d[1] * d[1] + d[2] * d[2] < law.still_sq)
                    });
                    if !moved {
                        return;
                    }
                    self.lists += 1;
                    for a in 0..3 {
                        self.listed[a].copy_from_slice(&p[a]);
                    }
                    self.list.clear();
                    let mut far = [0.0; N];
                    for i in 0..N - 1 {
                        let at = [p[0][i], p[1][i], p[2][i]];
                        let (x, y, z) = (&p[0][i + 1..N], &p[1][i + 1..N], &p[2][i + 1..N]);
                        let far = &mut far[..N - 1 - i];
                        for (((f, x), y), z) in far.iter_mut().zip(x).zip(y).zip(z) {
                            let d = [at[0] - x, at[1] - y, at[2] - z];
                            *f = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
                        }
                        for (j, f) in far.iter().enumerate() {
                            if *f < law.reach_sq {
                                self.list.push((i as u32, (i + 1 + j) as u32));
                            }
                        }
                    }
                    let room = self.list.len();
                    self.i.resize(room, 0);
                    self.j.resize(room, 0);
                    for of in [&mut self.r2, &mut self.w, &mut self.k, &mut self.s] {
                        of.resize(room, 0.0);
                    }
                    for of in &mut self.d {
                        of.resize(room, 0.0);
                    }
                }

                /// the pairs of the list nearer than the kernel, in the list's order: how many
                fn filter(&mut self, law: &Law) -> usize {
                    let p = &self.p;
                    let [dx, dy, dz] = &mut self.d;
                    let mut m = 0;
                    for &(i, j) in &self.list {
                        let (a, b) = (i as usize, j as usize);
                        let d = [p[0][a] - p[0][b], p[1][a] - p[1][b], p[2][a] - p[2][b]];
                        let r2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
                        self.i[m] = i;
                        self.j[m] = j;
                        dx[m] = d[0];
                        dy[m] = d[1];
                        dz[m] = d[2];
                        self.r2[m] = r2;
                        m += usize::from(r2 < law.h_sq);
                    }
                    m
                }

                /// `TODAY`: viscosity and cohesion take only the pairs the crate's step finds, through the cells
                /// the particles had at the start of the last pass; without it every pair in reach
                pub fn step<const CLOCK: bool, const TODAY: bool>(&mut self, law: &Law) {
                    let mut clock = Clock::<CLOCK>::new();
                    let mut spent = [0.0; PARTS.len()];
                    self.pairs = 0;
                    self.missed = 0;
                    for i in 0..N {
                        self.v[1][i] += law.fall;
                    }
                    for a in 0..3 {
                        for ((p, x), v) in self.p[a].iter_mut().zip(&self.x[a]).zip(&self.v[a]) {
                            *p = x + v * law.dt;
                        }
                    }
                    clock.part(&mut spent, 7);
                    for pass in 0..4 {
                        if TODAY && pass == 3 {
                            for (b, p) in self.before.iter_mut().zip(&self.p) {
                                b.copy_from_slice(p);
                            }
                        }

                        self.near(law);
                        clock.part(&mut spent, 0);
                        let m = self.filter(law);
                        self.pairs += m;
                        clock.part(&mut spent, 1);
                        {
                            let r2 = &self.r2[..m];
                            let (w, k, s) = (&mut self.w[..m], &mut self.k[..m], &mut self.s[..m]);
                            for (((r2, w), k), s) in r2.iter().zip(w).zip(k).zip(s) {
                                let d = law.h_sq - r2;
                                *w = law.mass * (law.w * d * d * d);
                                let r = r2.sqrt();
                                let e = law.h - r;
                                let g = law.g * e * e;
                                let of = g / r;
                                *k = if *r2 > 0.0 { of } else { 0.0 };
                                let g = if *r2 > 0.0 { g * law.vol } else { 0.0 };
                                *s = g * g;
                            }
                            for d in &mut self.d {
                                for (d, k) in d[..m].iter_mut().zip(&self.k[..m]) {
                                    *d *= *k;
                                }
                            }
                        }
                        clock.part(&mut spent, 2);
                        self.density.fill(law.own);
                        self.square.fill(0.0);
                        for of in &mut self.slope {
                            of.fill(0.0);
                        }
                        for n in 0..m {
                            let (a, b) = (self.i[n] as usize, self.j[n] as usize);
                            self.density[a] += self.w[n];
                            self.density[b] += self.w[n];
                            self.square[a] += self.s[n];
                            self.square[b] += self.s[n];
                            for c in 0..3 {
                                self.slope[c][a] += self.d[c][n];
                                self.slope[c][b] -= self.d[c][n];
                            }
                        }
                        clock.part(&mut spent, 3);
                        for i in 0..N {
                            let of = law.floor_at([self.p[0][i], self.p[1][i], self.p[2][i]]);
                            self.density[i] += of[0];
                            for c in 0..3 {
                                self.push[c][i] = of[c + 1] * law.per_rho;
                            }
                        }
                        clock.part(&mut spent, 4);
                        for i in 0..N {
                            let g = [0, 1, 2].map(|c| self.slope[c][i] * law.vol + self.push[c][i]);
                            let s = self.square[i] + (g[0] * g[0] + g[1] * g[1] + g[2] * g[2]);
                            let over = self.density[i] * law.per_rho - 1.0;
                            let over = if over > 0.0 { over } else { 0.0 };
                            self.lambda[i] = if s == 0.0 {
                                0.0
                            } else {
                                -over / (s + law.floor)
                            };
                        }
                        clock.part(&mut spent, 5);
                        for of in &mut self.change {
                            of.fill(0.0);
                        }
                        for n in 0..m {
                            let (a, b) = (self.i[n] as usize, self.j[n] as usize);
                            let k = self.lambda[a] + self.lambda[b];
                            for c in 0..3 {
                                let of = self.d[c][n] * k;
                                self.change[c][a] += of;
                                self.change[c][b] -= of;
                            }
                        }
                        for c in 0..3 {
                            for i in 0..N {
                                self.p[c][i] +=
                                    self.change[c][i] * law.vol + self.push[c][i] * self.lambda[i];
                            }
                        }
                        clock.part(&mut spent, 6);
                    }
                    for c in 0..3 {
                        for i in 0..N {
                            self.v[c][i] = (self.p[c][i] - self.x[c][i]) * law.per_dt;
                        }
                    }
                    // the flat floor: a centre below it is put on it and loses its speed across it
                    for i in 0..N {
                        if self.p[1][i] < 0.0 {
                            self.p[1][i] = 0.0;
                            self.v[1][i] = 0.0;
                        }
                    }
                    clock.part(&mut spent, 7);
                    self.near(law);
                    let m = self.filter(law);
                    for (w, r2) in self.w[..m].iter_mut().zip(&self.r2[..m]) {
                        let d = law.h_sq - r2;
                        *w = law.w * d * d * d;
                    }
                    for ((k, w), r2) in self.k[..m].iter_mut().zip(&self.w[..m]).zip(&self.r2[..m])
                    {
                        let of = *w / r2.sqrt() * law.tension;
                        *k = if *r2 > 0.0 { of } else { 0.0 };
                    }
                    for of in &mut self.change {
                        of.fill(0.0);
                    }
                    for n in 0..m {
                        let (a, b) = (self.i[n] as usize, self.j[n] as usize);
                        let w = self.w[n] * law.viscosity;
                        let (mut finds, mut found) = (true, true);
                        if TODAY {
                            let cell =
                                |of: &V, i: usize| [0, 1, 2].map(|c| (of[c][i] / law.h).floor());
                            let near =
                                |a: [$t; 3], b: [$t; 3]| (0..3).all(|c| (a[c] - b[c]).abs() <= 1.0);
                            finds = near(cell(&self.p, a), cell(&self.before, b));
                            found = near(cell(&self.p, b), cell(&self.before, a));
                            self.missed += usize::from(!finds) + usize::from(!found);
                        }
                        for c in 0..3 {
                            let of = (self.v[c][b] - self.v[c][a]) * w - self.d[c][n] * self.k[n];
                            if finds {
                                self.change[c][a] += of;
                            }
                            if found {
                                self.change[c][b] -= of;
                            }
                        }
                    }
                    self.bonds = 2 * m;
                    for c in 0..3 {
                        for (v, d) in self.v[c].iter_mut().zip(&self.change[c]) {
                            *v += *d;
                        }
                        self.x[c].copy_from_slice(&self.p[c]);
                    }
                    clock.part(&mut spent, 8);
                    self.spent = spent;
                }

                pub fn digest(&self, mut h: u64) -> u64 {
                    for c in self.x.iter().chain(&self.v).flatten() {
                        assert!(c.is_finite(), "no number");
                        for b in c.to_bits().to_le_bytes() {
                            h = (h ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01B3);
                        }
                    }
                    h
                }
            }
        }
    };
}
quick!(wide, f64);
quick!(narrow, f32);

fn word(b: &[u8]) -> u64 {
    u64::from_le_bytes(b.try_into().expect("8 bytes"))
}
fn vectors(b: &[u8]) -> Vec<Vec3Fix> {
    let one = |b: &[u8]| Fix128 {
        hi: word(&b[..8]) as i64,
        lo: word(&b[8..16]),
    };
    b.chunks_exact(48)
        .map(|v| Vec3Fix::new(one(v), one(&v[16..]), one(&v[32..])))
        .collect()
}
fn doubles(v: &[Vec3Fix]) -> Vec<[f64; 3]> {
    v.iter()
        .map(|p| [p.x.to_f64(), p.y.to_f64(), p.z.to_f64()])
        .collect()
}
/// what was done to the speeds between two steps (the scene's own settling, the hand)
fn between(ended: &[Vec3Fix], begins: &[Vec3Fix]) -> Vec<[f64; 3]> {
    doubles(
        &ended
            .iter()
            .zip(begins)
            .map(|(a, b)| *b - *a)
            .collect::<Vec<_>>(),
    )
}
fn fix(v: [f64; 3]) -> Vec3Fix {
    Vec3Fix::new(
        Fix128::from_f64(v[0]),
        Fix128::from_f64(v[1]),
        Fix128::from_f64(v[2]),
    )
}
fn apart(a: &[[f64; 3]], b: &[[f64; 3]]) -> f64 {
    let far = |(a, b): (&[f64; 3], &[f64; 3])| {
        (0..3)
            .map(|c| (a[c] - b[c]) * (a[c] - b[c]))
            .sum::<f64>()
            .sqrt()
    };
    a.iter().zip(b).map(far).fold(0.0, f64::max)
}

/// Height of the middle, highest centre, half width, farthest particle from the middle (cm), groups of particles
/// linked by less than the kernel, and the density of the block's inner half against rest
fn shape(p: &[[f64; 3]], h: f64, mass: f64) -> [f64; 6] {
    let n = p.len() as f64;
    let mid = [0, 1, 2].map(|c| p.iter().map(|p| p[c]).sum::<f64>() / n);
    let far =
        |a: &[f64; 3], b: &[f64; 3]| (0..3).map(|c| (a[c] - b[c]) * (a[c] - b[c])).sum::<f64>();
    let side = |p: &[f64; 3]| ((p[0] - mid[0]).powi(2) + (p[2] - mid[2]).powi(2)).sqrt();
    let mut seen = vec![false; p.len()];
    let mut groups = 0;
    for s in 0..p.len() {
        if seen[s] {
            continue;
        }
        groups += 1;
        seen[s] = true;
        let mut open = vec![s];
        while let Some(a) = open.pop() {
            for b in 0..p.len() {
                if !seen[b] && far(&p[a], &p[b]) < h * h {
                    seen[b] = true;
                    open.push(b);
                }
            }
        }
    }
    let w = 315.0 / (64.0 * std::f64::consts::PI * h.powi(9));
    let mut dense: Vec<f64> = p
        .iter()
        .map(|a| {
            p.iter()
                .map(|b| (h * h - far(a, b)).max(0.0).powi(3))
                .sum::<f64>()
                * w
                * mass
                / 1000.0
        })
        .collect();
    dense.sort_by(f64::total_cmp);
    [
        mid[1] * 100.0,
        p.iter().map(|p| p[1]).fold(0.0, f64::max) * 100.0,
        p.iter().map(side).fold(0.0, f64::max) * 100.0,
        p.iter().map(|p| far(p, &mid).sqrt()).fold(0.0, f64::max) * 100.0,
        f64::from(groups),
        dense[dense.len() / 2..].iter().sum::<f64>() / (dense.len() - dense.len() / 2) as f64,
    ]
}

#[derive(Default)]
struct Times {
    fixed: Vec<f64>,
    wide: Vec<f64>,
    narrow: Vec<f64>,
    parts: [[f64; PARTS.len()]; 2],
    pairs: usize,
}
impl Times {
    fn say(&mut self, name: &str) {
        for (what, v) in [
            ("fixed", &mut self.fixed),
            ("double", &mut self.wide),
            ("single", &mut self.narrow),
        ] {
            if v.is_empty() {
                continue;
            }
            v.sort_by(f64::total_cmp);
            println!(
                "TIME {name} {what} steps {} ms median {:.5} p95 {:.5} mean {:.5}",
                v.len(),
                v[v.len() / 2],
                v[v.len() * 95 / 100],
                v.iter().sum::<f64>() / v.len() as f64
            );
        }
        let n = self.wide.len() as f64;
        for (what, parts) in ["double", "single"].iter().zip(&self.parts) {
            print!("PART {name} {what} us");
            for (part, ms) in PARTS.iter().zip(parts) {
                print!(" {part} {:.2}", ms * 1000.0 / n);
            }
            println!(" unordered_pairs_in_4_passes {:.1}", self.pairs as f64 / n);
        }
    }
}

struct Both {
    laws: (wide::Law, narrow::Law),
    wide: [wide::Body; 3],
    missed: [usize; 3],
    narrow: [narrow::Body; 2],
    digest: [u64; 2],
}
impl Both {
    fn set(&mut self, x: &[[f64; 3]], v: &[[f64; 3]]) {
        self.wide.iter_mut().for_each(|b| b.set(x, v));
        self.narrow.iter_mut().for_each(|b| b.set(x, v));
    }
    /// one step of each, the first body without clocks, the second with
    fn step(&mut self, times: &mut Times) {
        let begin = Instant::now();
        self.wide[0].step::<false, false>(&self.laws.0);
        times.wide.push(begin.elapsed().as_nanos() as f64 / 1e6);
        let begin = Instant::now();
        self.narrow[0].step::<false, false>(&self.laws.1);
        times.narrow.push(begin.elapsed().as_nanos() as f64 / 1e6);
        self.wide[1].step::<true, false>(&self.laws.0);
        self.wide[2].step::<false, true>(&self.laws.0);
        self.missed[0] += self.wide[2].missed;
        self.missed[1] += self.wide[2].bonds;
        self.missed[2] = self.missed[2].max(self.wide[2].missed);
        self.narrow[1].step::<true, false>(&self.laws.1);
        for (sum, of) in times
            .parts
            .iter_mut()
            .zip([&self.wide[1].spent, &self.narrow[1].spent])
        {
            for (s, o) in sum.iter_mut().zip(of) {
                *s += o;
            }
        }
        times.pairs += self.wide[0].pairs;
        self.digest[0] = self.wide[0].digest(self.digest[0]);
        self.digest[1] = self.narrow[0].digest(self.digest[1]);
        assert_eq!(
            self.wide[0].digest(0),
            self.wide[1].digest(0),
            "the clocks changed the bits"
        );
        assert_eq!(
            self.narrow[0].digest(0),
            self.narrow[1].digest(0),
            "the clocks changed the bits"
        );
    }
    /// the hand's change of the speeds
    fn pull(&mut self, dv: &[[f64; 3]]) {
        for (i, dv) in dv.iter().enumerate() {
            for c in 0..3 {
                self.wide.iter_mut().for_each(|b| b.v[c][i] += dv[c]);
                self.narrow
                    .iter_mut()
                    .for_each(|b| b.v[c][i] += dv[c] as f32);
            }
        }
    }
}

#[allow(clippy::too_many_lines)]
fn main() {
    let file = std::env::args().nth(1).expect("the recording");
    let all = std::fs::read(file).expect("read");
    assert!(!all.is_empty() && all.len() % ROW == 0, "whole rows");
    let rows: Vec<&[u8]> = all.chunks_exact(ROW).collect();
    let states: Vec<Vec<Vec3Fix>> = rows
        .iter()
        .map(|r| vectors(&r[HEAD..HEAD + STATE]))
        .collect();
    let s = Fix128::from_ratio(53, 1000);
    let h = s + s;
    let config = FluidConfig {
        kernel_radius: h,
        rest_spacing: s,
        particle_mass: FluidConfig::lattice_mass(Fix128::from_int(1000), h, s),
        substeps: 1,
        iterations: 4,
        viscosity: Fix128::ONE,
        vorticity_strength: Fix128::ZERO,
        gravity: Vec3Fix::new(Fix128::ZERO, Fix128::from_ratio(-76, 10), Fix128::ZERO),
        ..FluidConfig::default()
    };
    let floor = SdfCollider::new_static(
        Box::new(ClosureSdf::new(|_, y, _| y, |_, _, _| (0.0, 1.0, 0.0))),
        Vec3Fix::ZERO,
        QuatFix::IDENTITY,
    )
    .expect("a field without walls");
    let side = 0.265 + 4.5;
    let mut fluid = Fluid::new(states[0][..N].to_vec(), config)
        .with_sdf_body(
            floor,
            fix([-side, -3.0 * 0.053, -side]),
            fix([side, 4.0 * 0.053, side]),
        )
        .expect("the field has no walls");
    assert!(fluid.set_body_friction(
        0,
        FrictionCoefficient::new(Fix128::ZERO).expect("not negative")
    ));
    let (sum, lo, inv, dims, nodes) = fluid.trial_parts();
    let (kernel, mass) = (h.to_f64(), fluid.config.particle_mass.to_f64());
    let scene = Scene {
        h: kernel,
        mass,
        rho: fluid.config.rest_density.to_f64(),
        floor: fluid.config.epsilon.to_f64() * sum,
        viscosity: fluid.config.viscosity.to_f64(),
        tension: fluid.config.surface_tension.to_f64(),
        pull: fluid.config.gravity.y.to_f64(),
        lo,
        inv,
        dims,
        nodes,
    };
    let mut quick = Both {
        laws: (wide::Law::new(&scene), narrow::Law::new(&scene)),
        wide: [wide::Body::new(), wide::Body::new(), wide::Body::new()],
        missed: [0; 3],
        narrow: [narrow::Body::new(), narrow::Body::new()],
        digest: [0xcbf2_9ce4_8422_2325; 2],
    };
    drop(scene);
    let fixed_step = |fluid: &mut Fluid, way: usize| {
        WAY.store(way, Relaxed);
        let begin = Instant::now();
        fluid.step(Fix128::from_ratio(1, 60)).expect("no walls");
        begin.elapsed().as_nanos() as f64 / 1e6
    };

    // 1. the settling and then rest, on their own, from the same first places
    assert!(
        rows[..600].iter().all(|r| r[0] == b's') && rows[600][0] != b's',
        "the settling"
    );
    fluid.positions.copy_from_slice(&states[0][..N]);
    fluid.velocities.copy_from_slice(&states[0][N..]);
    quick.set(&doubles(&states[0][..N]), &doubles(&states[0][N..]));
    let (mut settling, mut rest) = (Times::default(), Times::default());
    let mut shapes = [[0.0; 6]; 4];
    let mut most_groups = [0.0_f64; 4];
    let mut compared = 0;
    for n in 1..=2400usize {
        let times = if n > 600 { &mut rest } else { &mut settling };
        let ms = fixed_step(&mut fluid, usize::from(n % 20 != 0));
        if n % 20 == 0 {
            times.fixed.push(ms);
        }
        quick.step(times);
        let places = [
            doubles(&fluid.positions),
            quick.wide[0].places(),
            quick.narrow[0].places(),
            quick.wide[2].places(),
        ];
        if n < 600 {
            assert!(
                fluid.positions == states[n][..N],
                "step {n}: the recorded settling"
            );
            compared += 1;
            quick.pull(&between(&fluid.velocities, &states[n][N..]));
            fluid.velocities.copy_from_slice(&states[n][N..]);
        }
        if [1, 2, 3, 5, 10, 20, 30, 60, 120, 300, 600, 1200, 2400].contains(&n) {
            println!(
                "APART settling step {n} double_same_pairs {:e} m double {:e} m single {:e} m",
                apart(&places[0], &places[3]),
                apart(&places[0], &places[1]),
                apart(&places[0], &places[2])
            );
        }
        for k in 0..4 {
            let of = shape(&places[k], kernel, mass);
            most_groups[k] = most_groups[k].max(of[4]);
            if n > 1200 {
                for (s, o) in shapes[k].iter_mut().zip(of) {
                    *s += o / 1200.0;
                }
            }
        }
    }
    for ((name, of), most) in ["fixed", "double", "single", "double_same_pairs"]
        .iter()
        .zip(&shapes)
        .zip(most_groups)
    {
        println!(
            "SHAPE rest {name} mean over steps 1201 to 2400: middle_cm {:.4} top_cm {:.4} half_width_cm {:.4} reach_cm {:.4} groups {:.3} inner_density {:.5} most_groups_ever {most}",
            of[0], of[1], of[2], of[3], of[4], of[5]
        );
    }

    // 2. the two arms with the hand's recorded changes of speed, begun again from the recorded places every 60 steps
    let low = |v: &[Vec3Fix]| v[..N].iter().map(|p| p.y.to_f64()).fold(f64::MAX, f64::min);
    let sinks = |v: &[Vec3Fix]| v[N..].iter().map(|p| p.y.to_f64()).sum::<f64>() < 0.0;
    let mut groups = vec![("settling", settling), ("rest", rest)];
    for (arm, landing, other) in [
        (b'p', "landing_hard", "other_hard"),
        (b'5', "landing_soft", "other_soft"),
    ] {
        let of: Vec<usize> = (0..rows.len()).filter(|&k| rows[k][0] == arm).collect();
        assert!(
            of.len() > 600 && of[of.len() - 1] - of[0] + 1 == of.len(),
            "a whole arm"
        );
        let touches: Vec<usize> = of[1..]
            .iter()
            .copied()
            .filter(|&k| low(&states[k]) < 0.01 && low(&states[k - 1]) >= 0.01 && sinks(&states[k]))
            .collect();
        let (mut on, mut off) = (Times::default(), Times::default());
        let mut far = [[0.0_f64; 60]; 3];
        for (n, &k) in of[..of.len() - 1].iter().enumerate() {
            if n % 60 == 0 {
                quick.set(&doubles(&states[k][..N]), &doubles(&states[k][N..]));
            }
            fluid.positions.copy_from_slice(&states[k][..N]);
            fluid.velocities.copy_from_slice(&states[k][N..]);
            let times = if touches.iter().any(|t| (*t..*t + 20).contains(&k)) {
                &mut on
            } else {
                &mut off
            };
            let ms = fixed_step(&mut fluid, usize::from(n % 4 != 0));
            if n % 4 == 0 {
                times.fixed.push(ms);
            }
            assert!(
                fluid.positions == states[k + 1][..N],
                "step {k}: the recorded places"
            );
            compared += 1;
            quick.step(times);
            let places = doubles(&fluid.positions);
            far[0][n % 60] = far[0][n % 60].max(apart(&places, &quick.wide[0].places()));
            far[1][n % 60] = far[1][n % 60].max(apart(&places, &quick.narrow[0].places()));
            far[2][n % 60] = far[2][n % 60].max(apart(&places, &quick.wide[2].places()));
            quick.pull(&between(&fluid.velocities, &states[k + 1][N..]));
        }
        for n in [1, 2, 3, 5, 10, 20, 30, 60] {
            println!(
                "APART {landing} and {other} after {n} steps, the largest of all beginnings: double_same_pairs {:e} m double {:e} m single {:e} m",
far[2][n - 1],
                far[0][n - 1],
                far[1][n - 1]
            );
        }
        println!("PAIRS so far, viscosity and cohesion: {} of {} ordered pairs in reach not found through the cells, at most {} in a step", quick.missed[0], quick.missed[1], quick.missed[2]);
        groups.push((landing, on));
        groups.push((other, off));
    }
    for (name, times) in &mut groups {
        times.say(name);
    }
    println!(
        "LISTS made {} in {} steps",
        quick.wide[0].lists(),
        2400 + rows.len() - 600 - 2
    );
    println!(
        "DIGEST double {:016x} single {:016x}",
        quick.digest[0], quick.digest[1]
    );
    assert!(compared > 1000, "compared {compared}");
    println!("SAME fixed places in {compared} steps");
}
