//! A fluid step in 64-bit and in 32-bit floating point, the crate's method for a block of particles on one flat floor
//! without friction. A trial: only `+ - * /` and the square root, the pairs always in the order of their two numbers,
//! those farther than the kernel left out before any sum, so the bits do not depend on when the list was made.
#![allow(dead_code)]

pub const PARTS: [&str; 9] = [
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

/// a body of any of the numbers below
pub trait Trial {
    fn step(&mut self);
    fn add_speeds(&mut self, changes: &[[f64; 3]]);
    fn places(&self) -> Vec<[f64; 3]>;
    fn speeds(&self) -> Vec<[f64; 3]>;
    fn given(&self) -> [f64; 3];
    fn pairs(&self) -> [usize; 5];
    fn densities(&self) -> Vec<f64>;
}

/// The scene's numbers, in doubles
pub struct Scene {
    pub h: f64,
    pub mass: f64,
    pub rho: f64,
    pub floor: f64,
    pub viscosity: f64,
    pub tension: f64,
    pub pull: f64,
    pub lo: [f64; 3],
    pub inv: f64,
    pub dims: [usize; 3],
    pub nodes: Vec<[f64; 4]>,
}

macro_rules! quick {
    ($name:ident, $t:ident, $n:literal) => {
        pub mod $name {
            use super::{Scene, Trial, PARTS};
            const N: usize = $n;
            use std::time::Instant;
            type P = [$t; 3];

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
                pub fall: $t,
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

                /// a wrong limit, ten times half the margin: the count of missed pairs must see it
                pub fn stale(mut self) -> Self {
                    self.still_sq *= 100.0;
                    self
                }

                /// `[rho, grad]` of the floor at a point, 0 outside the map; below its lowest nodes these are read
                fn floor_at(&self, p: [$t; 3]) -> [$t; 4] {
                    let cell = 1.0 / self.inv;
                    let p = [p[0] - (p[0] * self.inv).floor() * cell, p[1], p[2] - (p[2] * self.inv).floor() * cell];
                    let mut at = [0usize; 3];
                    let mut t = [0.0; 3];
                    for a in 0..3 {
                        let f = (p[a] - self.lo[a]) * self.inv;
                        let f = if a == 1 && f < 0.0 { 0.0 } else { f };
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
                pub x: Vec<P>,
                pub v: Vec<P>,
                p: Vec<P>,
                listed: Vec<P>,
                /// the list: the partners of particle i are `to[from[i]..from[i + 1]]`, all greater than i, rising
                to: Vec<u32>,
                from: Vec<usize>,
                lists: usize,
                /// the pairs of it nearer than the kernel, the same way
                j: Vec<u32>,
                at: Vec<usize>,
                d: Vec<P>,
                r2: Vec<$t>,
                w: Vec<$t>,
                k: Vec<$t>,
                s: Vec<$t>,
                /// slope, density and sum of squares
                sum: Vec<[$t; 5]>,
                lambda: Vec<$t>,
                push: Vec<P>,
                change: Vec<P>,
                pub spent: [f64; PARTS.len()],
                pub pairs: [usize; 5],
                pub densities: Vec<f64>,
                /// what the floor gave the body in this step (N s)
                pub given: P,
                /// pairs nearer than the kernel that were not in the list, counted over all pairs in every pass
                pub missed: usize,
                /// with `CHECK`, over all steps, per axis: the largest place, speed, and for one particle the sum of the
                /// absolute pair corrections in one pass, the floor's push in one pass, the sum of the absolute viscosity
                /// and cohesion terms
                pub most: [P; 5],
                /// the next step gives the bond of the nearest pair to one side only: the balance must see it
                pub one_sided: bool,
                /// how deep the deepest centre was below the floor before it was put on it, in this step
                pub deepest: $t,
                /// with `tell`, what each term gave each particle's speed in this step: the pairs' corrections of the four
                /// passes, the floor's push of the four passes, the stop at the floor, viscosity, cohesion
                pub tell: bool,
                pub terms: Vec<[P; 11]>,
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

            impl Body {
                pub fn new() -> Self {
                    let none = || vec![[0.0; 3]; N];
                    Self {
                        x: none(),
                        v: none(),
                        p: none(),
                        listed: Vec::new(),
                        to: Vec::new(),
                        from: vec![0; N + 1],
                        lists: 0,
                        j: Vec::new(),
                        at: vec![0; N + 1],
                        d: Vec::new(),
                        r2: Vec::new(),
                        w: Vec::new(),
                        k: Vec::new(),
                        s: Vec::new(),
                        sum: vec![[0.0; 5]; N],
                        lambda: vec![0.0; N],
                        push: none(),
                        change: none(),
                        spent: [0.0; PARTS.len()],
                        pairs: [0; 5],
                        densities: vec![0.0; N],
                        given: [0.0; 3],
                        missed: 0,
                        most: [[0.0; 3]; 5],
                        one_sided: false,
                        deepest: 0.0,
                        tell: false,
                        terms: Vec::new(),
                    }
                }

                pub fn set(&mut self, x: &[[f64; 3]], v: &[[f64; 3]]) {
                    assert!(x.len() == N && v.len() == N, "another number of particles");
                    assert!(
                        x.iter().chain(v).flatten().all(|c| c.is_finite()),
                        "no number"
                    );
                    for (to, of) in self.x.iter_mut().zip(x).chain(self.v.iter_mut().zip(v)) {
                        *to = of.map(|c| c as $t);
                    }
                }

                fn top(&mut self, of: usize, v: P) {
                    for (top, v) in self.most[of].iter_mut().zip(v) {
                        let v = v.abs();
                        // a number that is none stays seen
                        if !(v <= *top) {
                            *top = v;
                        }
                    }
                }

                pub fn places(&self) -> Vec<[f64; 3]> {
                    self.x.iter().map(|p| p.map(f64::from)).collect()
                }
                pub fn speeds(&self) -> Vec<[f64; 3]> {
                    self.v.iter().map(|p| p.map(f64::from)).collect()
                }

                pub fn lists(&self) -> usize {
                    self.lists
                }

                /// Makes the list of the pairs nearer than the kernel and a margin again, when it may lack one. With
                /// `e_i` = how far particle i has moved since the list was made, less any one vector `c` for all,
                /// a pair's difference has changed by `e_i - e_j`, by at most `|e_i| + |e_j|`. While every `|e_i|` is
                /// below half the margin, a pair left out, farther than kernel + margin then, is farther than the
                /// kernel now. The bound holds for every `c`; the middle of the box of all moves is taken, so the
                /// body's own way does not count. The limit is 1 % below half the margin, far more than the rounding.
                fn near(&mut self, law: &Law) {
                    if self.listed.len() == N {
                        let (mut lo, mut hi) = ([$t::MAX; 3], [$t::MIN; 3]);
                        for (p, l) in self.p.iter().zip(&self.listed) {
                            for c in 0..3 {
                                let d = p[c] - l[c];
                                lo[c] = if d < lo[c] { d } else { lo[c] };
                                hi[c] = if d > hi[c] { d } else { hi[c] };
                            }
                        }
                        let mid = [0, 1, 2].map(|c| (lo[c] + hi[c]) * 0.5);
                        let still = self.p.iter().zip(&self.listed).all(|(p, l)| {
                            let d = [0, 1, 2].map(|c| p[c] - l[c] - mid[c]);
                            d[0] * d[0] + d[1] * d[1] + d[2] * d[2] < law.still_sq
                        });
                        if still {
                            return;
                        }
                    }
                    self.lists += 1;
                    self.listed.clone_from(&self.p);
                    let mut of = [[0.0; N]; 3];
                    for (i, p) in self.p.iter().enumerate() {
                        for c in 0..3 {
                            of[c][i] = p[c];
                        }
                    }
                    self.to.clear();
                    let mut far = [0.0; N];
                    for i in 0..N {
                        self.from[i] = self.to.len();
                        let at = self.p[i];
                        let far = &mut far[..N - 1 - i];
                        for (((f, x), y), z) in far
                            .iter_mut()
                            .zip(&of[0][i + 1..])
                            .zip(&of[1][i + 1..])
                            .zip(&of[2][i + 1..])
                        {
                            let d = [at[0] - x, at[1] - y, at[2] - z];
                            *f = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
                        }
                        for (j, f) in far.iter().enumerate() {
                            if *f < law.reach_sq {
                                self.to.push((i + 1 + j) as u32);
                            }
                        }
                    }
                    self.from[N] = self.to.len();
                    let room = self.to.len();
                    self.j.resize(room, 0);
                    self.d.resize(room, [0.0; 3]);
                    for of in [&mut self.r2, &mut self.w, &mut self.k, &mut self.s] {
                        of.resize(room, 0.0);
                    }
                }

                /// the pairs of the list nearer than the kernel, in the list's order: how many
                fn filter<const CHECK: bool>(&mut self, law: &Law) -> usize {
                    let mut m = 0;
                    for i in 0..N {
                        self.at[i] = m;
                        let a = self.p[i];
                        for &j in &self.to[self.from[i]..self.from[i + 1]] {
                            let b = self.p[j as usize];
                            let d = [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
                            let r2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
                            self.j[m] = j;
                            self.d[m] = d;
                            self.r2[m] = r2;
                            m += usize::from(r2 < law.h_sq);
                        }
                    }
                    self.at[N] = m;
                    if CHECK {
                        let mut all = 0;
                        for (i, a) in self.p.iter().enumerate() {
                            for b in &self.p[i + 1..] {
                                let d = [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
                                all +=
                                    usize::from(d[0] * d[0] + d[1] * d[1] + d[2] * d[2] < law.h_sq);
                            }
                        }
                        self.missed += all - m;
                    }
                    m
                }

                /// One step. `CLOCK`: the time of every part in `spent`; `CHECK`: every pass counts the pairs again
                /// over all pairs.
                pub fn step<const CLOCK: bool, const CHECK: bool>(&mut self, law: &Law) {
                    let mut clock = Clock::<CLOCK>::new();
                    let mut spent = [0.0; PARTS.len()];
                    self.pairs = [0; 5];
                    self.missed = 0;
                    let mut given = [0.0; 3];
                    if self.tell {
                        self.terms = vec![[[0.0; 3]; 11]; N];
                    }
                    for ((p, x), v) in self.p.iter_mut().zip(&self.x).zip(&mut self.v) {
                        v[1] += law.fall;
                        *p = [0, 1, 2].map(|c| x[c] + v[c] * law.dt);
                    }
                    clock.part(&mut spent, 7);
                    for pass in 0..4 {
                        self.near(law);
                        clock.part(&mut spent, 0);
                        let m = self.filter::<CHECK>(law);
                        self.pairs[pass] = m;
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
                            for (d, k) in self.d[..m].iter_mut().zip(&self.k[..m]) {
                                *d = d.map(|c| c * *k);
                            }
                        }
                        clock.part(&mut spent, 2);
                        self.sum.fill([0.0, 0.0, 0.0, law.own, 0.0]);
                        for i in 0..N {
                            let row = self.at[i]..self.at[i + 1];
                            let mut a = self.sum[i];
                            for (((&j, d), w), s) in self.j[row.clone()]
                                .iter()
                                .zip(&self.d[row.clone()])
                                .zip(&self.w[row.clone()])
                                .zip(&self.s[row])
                            {
                                let b = &mut self.sum[j as usize];
                                for c in 0..3 {
                                    a[c] += d[c];
                                    b[c] -= d[c];
                                }
                                a[3] += *w;
                                b[3] += *w;
                                a[4] += *s;
                                b[4] += *s;
                            }
                            self.sum[i] = a;
                        }
                        clock.part(&mut spent, 3);
                        for (i, ((p, sum), push)) in self
                            .p
                            .iter()
                            .zip(&mut self.sum)
                            .zip(&mut self.push)
                            .enumerate()
                        {
                            let of = law.floor_at(*p);
                            sum[3] += of[0];
                            self.densities[i] = sum[3];
                            *push = [
                                of[1] * law.per_rho,
                                of[2] * law.per_rho,
                                of[3] * law.per_rho,
                            ];
                        }
                        clock.part(&mut spent, 4);
                        for ((lambda, sum), push) in
                            self.lambda.iter_mut().zip(&self.sum).zip(&self.push)
                        {
                            let g = [0, 1, 2].map(|c| sum[c] * law.vol + push[c]);
                            let s = sum[4] + (g[0] * g[0] + g[1] * g[1] + g[2] * g[2]);
                            let over = sum[3] * law.per_rho - 1.0;
                            let over = if over > 0.0 { over } else { 0.0 };
                            *lambda = if s == 0.0 {
                                0.0
                            } else {
                                -over / (s + law.floor)
                            };
                        }
                        clock.part(&mut spent, 5);
                        self.change.fill([0.0; 3]);
                        for i in 0..N {
                            let row = self.at[i]..self.at[i + 1];
                            let (mut a, own) = (self.change[i], self.lambda[i]);
                            for (&j, d) in self.j[row.clone()].iter().zip(&self.d[row]) {
                                let j = j as usize;
                                let k = own + self.lambda[j];
                                let b = &mut self.change[j];
                                for c in 0..3 {
                                    let of = d[c] * k;
                                    a[c] += of;
                                    b[c] -= of;
                                }
                            }
                            self.change[i] = a;
                        }
                        for (((p, change), push), lambda) in self
                            .p
                            .iter_mut()
                            .zip(&self.change)
                            .zip(&self.push)
                            .zip(&self.lambda)
                        {
                            for c in 0..3 {
                                let of = push[c] * *lambda;
                                given[c] += of;
                                p[c] += change[c] * law.vol + of;
                            }
                        }
                        for (i, t) in self.terms.iter_mut().enumerate() {
                            t[pass] = self.change[i].map(|c| c * law.vol * law.per_dt);
                            t[4 + pass] = self.push[i].map(|c| c * self.lambda[i] * law.per_dt);
                        }
                        if CHECK {
                            let mut all = vec![[0.0; 3]; N];
                            for i in 0..N {
                                for n in self.at[i]..self.at[i + 1] {
                                    let j = self.j[n] as usize;
                                    let k = self.lambda[i] + self.lambda[j];
                                    for c in 0..3 {
                                        let of = (self.d[n][c] * k * law.vol).abs();
                                        all[i][c] += of;
                                        all[j][c] += of;
                                    }
                                }
                            }
                            for i in 0..N {
                                self.top(0, self.p[i]);
                                self.top(2, all[i]);
                                self.top(3, self.push[i].map(|c| c * self.lambda[i]));
                            }
                        }
                        clock.part(&mut spent, 6);
                    }
                    // the flat floor: a centre below it is put on it and loses its speed across it
                    let (mut stopped, mut deepest) = (0.0, 0.0);
                    // the largest speeds before a centre is stopped, with `CHECK`
                    let mut before: P = [0.0; 3];
                    for (i, ((p, x), v)) in self.p.iter_mut().zip(&self.x).zip(&mut self.v).enumerate() {
                        *v = [0, 1, 2].map(|c| (p[c] - x[c]) * law.per_dt);
                        if CHECK {
                            for (top, v) in before.iter_mut().zip(*v) {
                                // a number that is none stays seen
                                if !(v.abs() <= *top) {
                                    *top = v.abs();
                                }
                            }
                        }
                        if p[1] < 0.0 {
                            deepest = if -p[1] > deepest { -p[1] } else { deepest };
                            stopped -= v[1];
                            if self.tell {
                                self.terms[i][8][1] = -v[1];
                            }
                            p[1] = 0.0;
                            v[1] = 0.0;
                        }
                    }
                    if CHECK {
                        self.top(1, before);
                    }
                    self.given = given.map(|c| c * law.per_dt * law.mass);
                    self.given[1] += stopped * law.mass;
                    self.deepest = deepest;
                    clock.part(&mut spent, 7);
                    self.near(law);
                    let m = self.filter::<CHECK>(law);
                    self.pairs[4] = m;
                    for ((k, w), r2) in self.k[..m]
                        .iter_mut()
                        .zip(&mut self.w[..m])
                        .zip(&self.r2[..m])
                    {
                        let d = law.h_sq - r2;
                        *w = law.w * d * d * d;
                        let of = *w / r2.sqrt() * law.tension;
                        *k = if *r2 > 0.0 { of } else { 0.0 };
                    }
                    self.change.fill([0.0; 3]);
                    for i in 0..N {
                        let row = self.at[i]..self.at[i + 1];
                        let (mut a, own) = (self.change[i], self.v[i]);
                        for (((&j, d), w), k) in self.j[row.clone()]
                            .iter()
                            .zip(&self.d[row.clone()])
                            .zip(&self.w[row.clone()])
                            .zip(&self.k[row])
                        {
                            let j = j as usize;
                            let w = *w * law.viscosity;
                            let (other, b) = (self.v[j], &mut self.change[j]);
                            for c in 0..3 {
                                let of = (other[c] - own[c]) * w - d[c] * *k;
                                a[c] += of;
                                b[c] -= of;
                            }
                        }
                        self.change[i] = a;
                    }
                    if self.tell {
                        for i in 0..N {
                            for n in self.at[i]..self.at[i + 1] {
                                let j = self.j[n] as usize;
                                for c in 0..3 {
                                    let of = (self.v[j][c] - self.v[i][c]) * (self.w[n] * law.viscosity);
                                    let bond = self.d[n][c] * self.k[n];
                                    self.terms[i][9][c] += of;
                                    self.terms[j][9][c] -= of;
                                    self.terms[i][10][c] -= bond;
                                    self.terms[j][10][c] += bond;
                                }
                            }
                        }
                    }
                    if CHECK {
                        let mut all = vec![[0.0; 3]; N];
                        let mut nearest = (law.h_sq, [0; 2], [0.0; 3]);
                        for i in 0..N {
                            for n in self.at[i]..self.at[i + 1] {
                                let j = self.j[n] as usize;
                                let of = [0, 1, 2].map(|c| {
                                    (self.v[j][c] - self.v[i][c]) * (self.w[n] * law.viscosity)
                                        - self.d[n][c] * self.k[n]
                                });
                                if self.r2[n] < nearest.0 {
                                    nearest = (self.r2[n], [i, j], of);
                                }
                                for c in 0..3 {
                                    all[i][c] += of[c].abs();
                                    all[j][c] += of[c].abs();
                                }
                            }
                        }
                        for i in 0..N {
                            self.top(4, all[i]);
                            self.top(1, self.v[i]);
                            self.top(1, [0, 1, 2].map(|c| self.v[i][c] + self.change[i][c]));
                        }
                        if self.one_sided {
                            self.one_sided = false;
                            for c in 0..3 {
                                self.change[nearest.1[1]][c] += nearest.2[c];
                            }
                        }
                    }
                    for (v, d) in self.v.iter_mut().zip(&self.change) {
                        for c in 0..3 {
                            v[c] += d[c];
                        }
                    }
                    self.x.copy_from_slice(&self.p);
                    clock.part(&mut spent, 8);
                    self.spent = spent;
                }

                /// over all bits of the places, then the speeds, axis by axis; ends the program at a number that is none
                pub fn digest(&self, mut h: u64) -> u64 {
                    for of in [&self.x, &self.v] {
                        for c in 0..3 {
                            for p in of {
                                assert!(p[c].is_finite(), "no number");
                                for b in p[c].to_bits().to_le_bytes() {
                                    h = (h ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01B3);
                                }
                            }
                        }
                    }
                    h
                }
            }

            impl Trial for (Law, Body) {
                fn step(&mut self) {
                    self.1.step::<false, false>(&self.0);
                }
                fn add_speeds(&mut self, changes: &[[f64; 3]]) {
                    assert!(changes.len() == N, "another number of particles");
                    for (v, by) in self.1.v.iter_mut().zip(changes) {
                        for c in 0..3 {
                            v[c] += by[c] as $t;
                        }
                    }
                }
                fn places(&self) -> Vec<[f64; 3]> {
                    self.1.places()
                }
                fn speeds(&self) -> Vec<[f64; 3]> {
                    self.1.speeds()
                }
                fn given(&self) -> [f64; 3] {
                    self.1.given
                }
                fn pairs(&self) -> [usize; 5] {
                    self.1.pairs
                }
                fn densities(&self) -> Vec<f64> {
                    self.1.densities.clone()
                }
            }
            pub fn made(scene: &Scene, x: &[[f64; 3]], v: &[[f64; 3]]) -> Box<dyn Trial> {
                let mut body = Body::new();
                body.set(x, v);
                Box::new((Law::new(scene), body))
            }
        }
    };
}
quick!(whole, f64, 250);
quick!(some, f64, 60);
quick!(eight, f64, 8);
quick!(one, f64, 1);
