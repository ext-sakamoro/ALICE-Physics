//! Oracles for `wave_field::WaveFieldParticipant`, the flat wave field as a resident of
//! the world. Every field is made by `PhysicsWorld::step`; what is expected is written
//! here from the formula, in `f64` or in whole numbers.
//!
//! | what | expected from |
//! |---|---|
//! | size and fall-off of a round wave | `(k J₀ / 4) abs(H₀(k r))`, at two resolutions |
//! | wave length along an axis and a diagonal | the lattice's dispersion relation |
//! | steady field in free cells and in glass, any direction | the same relation, node by node |
//! | glass slab in a channel | the slab formula of one guided mode, at two resolutions |
//! | open edge | the same source in a field too large to answer |
//! | closed box | the recurrence of a cavity mode |
//! | clock | `⌊sum of the frames / τ⌋` in 256-bit whole numbers |
//! | sources | sum of the single runs; phase counted in `u128` |
//!
//! One lattice step is 1/60 s in most scenes and the world steps by it, so a frame is a
//! lattice step; `J₀ = 1` and the period is given in lattice steps.
#![cfg(feature = "std")]
#![allow(
    clippy::disallowed_methods,
    reason = "analytic reference: f64 closed forms of waves, slabs and cavity modes"
)]

use alice_physics_core::math::Fix128;
use alice_physics_core::maxwell_fdtd::{theoretical_pml_reflection, Component};
use alice_physics_core::wave_field::{
    WaveAxis, WaveFieldConfig, WaveFieldError, WaveFieldParticipant, WaveSource, WAVE_FIELD_EDGE,
    WAVE_FIELD_MAX_SIDE, WAVE_FIELD_MAX_SOURCES, WAVE_FIELD_MIN_SIDE, WAVE_FIELD_PARTICIPANT_KIND,
};
use alice_physics_core::world_participant::{
    Participant, ParticipantFault, StateError, WorldFault,
};
use alice_physics_core::{PhysicsConfig, PhysicsWorld, WorldSnapshotError};
use std::f64::consts::PI;

/// Bytes before the sources, and of one source.
const HEAD: usize = 36;
const SOURCE: usize = 72;
/// The Courant number of the wave field.
const S: f64 = 0.5;

fn f(x: Fix128) -> f64 {
    if x.is_negative() {
        -(-x).to_f64()
    } else {
        x.to_f64()
    }
}

fn raw(x: Fix128) -> i128 {
    (i128::from(x.hi) << 64) | i128::from(x.lo)
}

/// One lattice step of the common field (s).
fn tau() -> Fix128 {
    Fix128::ONE / Fix128::from_int(60)
}

fn row(x: usize, z: usize, along: WaveAxis, nodes: usize, period: i64) -> WaveSource {
    WaveSource {
        x,
        z,
        along,
        nodes,
        amplitude: Fix128::ONE,
        period: tau() * Fix128::from_int(period),
    }
}

/// `nx × nz` free cells of 1 m, 30 m/s, so that a lattice step is 1/60 s.
fn free(nx: usize, nz: usize, open: bool, sources: Vec<WaveSource>) -> WaveFieldConfig {
    WaveFieldConfig {
        nx,
        nz,
        cell: Fix128::ONE,
        speed: Fix128::from_int(30),
        open_x: open,
        open_z: open,
        eps: Vec::new(),
        sigma: Vec::new(),
        sources,
    }
}

struct Scene {
    world: PhysicsWorld,
}

impl Scene {
    fn new(config: &WaveFieldConfig) -> Self {
        let mut world = PhysicsWorld::new(PhysicsConfig::default());
        let field = WaveFieldParticipant::new(config).expect("a field within its limits");
        world.add_participant_typed(field).expect("register");
        Self { world }
    }

    fn step(&mut self, dt: Fix128) {
        self.world.step(dt).expect("nothing here is refused");
    }

    fn steps(&mut self, n: usize) {
        for _ in 0..n {
            self.step(tau());
        }
    }

    fn with<R>(&mut self, look: impl FnOnce(&mut WaveFieldParticipant) -> R) -> R {
        self.world
            .with_participant_mut::<WaveFieldParticipant, _>(0, look)
            .expect("the wave field")
    }

    fn payload(&mut self) -> Vec<u8> {
        self.with(|w| payload(w))
    }

    /// `Ez` at every node, `x + (nx + 1) z`.
    fn field(&mut self) -> Vec<f64> {
        self.with(|w| {
            let (nx, nz, _) = w.grid().dims();
            (0..=nz)
                .flat_map(|z| (0..=nx).map(move |x| (x, z)))
                .map(|(x, z)| f(w.field(x, z).expect("a node")))
                .collect()
        })
    }

    /// The steady oscillation at every node, `2 / N Σ E(n) e^{-2πi n / period}` over
    /// `turns` whole turns that follow `settle` steps.
    fn phasors(&mut self, period: usize, settle: usize, turns: usize) -> Vec<Complex> {
        self.steps(settle);
        let count = self.field().len();
        let mut sum = vec![Complex(0.0, 0.0); count];
        let n = period * turns;
        for t in 0..n {
            self.steps(1);
            let (s, c) = (2.0 * PI * t as f64 / period as f64).sin_cos();
            for (a, e) in sum.iter_mut().zip(self.field()) {
                a.0 += 2.0 * e * c / n as f64;
                a.1 -= 2.0 * e * s / n as f64;
            }
        }
        sum
    }
}

fn payload(w: &WaveFieldParticipant) -> Vec<u8> {
    let mut out = Vec::new();
    w.write_state(&mut out);
    out
}

#[derive(Clone, Copy, Debug)]
struct Complex(f64, f64);

impl Complex {
    fn plus(self, o: Self) -> Self {
        Self(self.0 + o.0, self.1 + o.1)
    }
    fn times(self, o: Self) -> Self {
        Self(self.0 * o.0 - self.1 * o.1, self.0 * o.1 + self.1 * o.0)
    }
    fn scaled(self, a: f64) -> Self {
        Self(self.0 * a, self.1 * a)
    }
    fn minus(self, o: Self) -> Self {
        self.plus(o.scaled(-1.0))
    }
    fn over(self, o: Self) -> Self {
        let d = o.0 * o.0 + o.1 * o.1;
        self.times(Self(o.0 / d, -o.1 / d))
    }
    fn size(self) -> f64 {
        self.0.hypot(self.1)
    }
    fn turn(angle: f64) -> Self {
        Self(angle.cos(), angle.sin())
    }
}

/// `|H₀(x)|` for `x ≥ 9`, from its expansion in `1/x²`; the first term left out is
/// below `10⁻⁵`.
fn hankel0(x: f64) -> f64 {
    assert!(x >= 9.0);
    let q = 1.0 / (x * x);
    (2.0 / (PI * x) * (1.0 - q / 8.0 + 27.0 / 128.0 * q * q)).sqrt()
}

/// The wave number per cell along an axis (`diagonal = false`) or a diagonal, in glass
/// of permittivity `eps`: `eps sin²(π/P) / S² = sin²(kx/2) + sin²(kz/2)`.
fn lattice_k(period: f64, eps: f64, diagonal: bool) -> f64 {
    let left = (PI / period).sin().powi(2) * eps / (S * S);
    if diagonal {
        2.0 * std::f64::consts::SQRT_2 * (left / 2.0).sqrt().asin()
    } else {
        2.0 * left.sqrt().asin()
    }
}

#[test]
fn a_round_wave_has_the_size_and_fall_off_of_the_line_source() {
    // the same place in wave lengths at two resolutions: 1.5 and 3 wave lengths away
    let mut off = Vec::new();
    for period in [20usize, 40] {
        let wave = period / 2;
        let n = 2 * (3 * wave + 6 + WAVE_FIELD_EDGE);
        let c = n / 2;
        let mut s = Scene::new(&free(
            n,
            n,
            true,
            vec![row(c, c, WaveAxis::X, 1, period as i64)],
        ));
        let a = s.phasors(period, 2 * n + 4 * period, 2);
        let k = 2.0 * PI / (S * period as f64);
        let mut worst: f64 = 0.0;
        for r in [3 * wave / 2, 3 * wave] {
            let expected = k / 4.0 * hankel0(k * r as f64);
            for at in [
                c + r + (n + 1) * c,
                c - r + (n + 1) * c,
                c + (n + 1) * (c + r),
            ] {
                let error = a[at].size() / expected - 1.0;
                println!(
                    "P {period} r {r}: {:.6} against {expected:.6}, {error:+.5}",
                    a[at].size()
                );
                worst = worst.max(error.abs());
            }
        }
        off.push(worst);
    }
    // second order: a wave of 10 cells is off by (k)² / 16 = 2.5 %, one of 20 by a quarter
    assert!(off[0] < 0.03 && off[1] < 0.0075, "{off:?}");
    let order = off[0] / off[1];
    assert!(
        (3.0..5.0).contains(&order),
        "falls by {order}, not fourfold"
    );
}

#[test]
fn a_wave_has_the_length_of_the_dispersion_relation() {
    let (period, n) = (20usize, 84usize);
    let c = n / 2;
    let mut s = Scene::new(&free(n, n, true, vec![row(c, c, WaveAxis::X, 1, 20)]));
    let a = s.phasors(period, 2 * n + 80, 2);
    // the phase of H₀: x − π/4 − 1/(8x) + 25/(384 x³) (Abramowitz and Stegun 9.2.29)
    let far = |k: f64, r: f64| k * r - 1.0 / (8.0 * k * r);
    for (name, diagonal, dz) in [("axis", false, 0usize), ("diagonal", true, 1)] {
        let cells = if diagonal {
            std::f64::consts::SQRT_2
        } else {
            1.0
        };
        let (from, to) = (12usize, 30usize);
        let mut phase = 0.0;
        for r in from..to {
            let at = |r: usize| a[c + r + (n + 1) * (c + dz * r)];
            let q = at(r + 1).over(at(r));
            phase += q.1.atan2(q.0).abs();
        }
        let expected = |k: f64| far(k, to as f64 * cells) - far(k, from as f64 * cells);
        let lattice = expected(lattice_k(20.0, 1.0, diagonal));
        let continuum = expected(2.0 * PI / 10.0);
        println!("{name}: phase {phase:.4}, lattice {lattice:.4}, continuum {continuum:.4}");
        // 1e-3 of the wave from the open edge, and the next term of H₀, 25/(384 (kr)³) = 1.5e-4
        assert!((phase - lattice).abs() < 0.01, "{name}");
        assert!(
            (phase - continuum).abs() > 0.05,
            "{name}: the scene tells them apart"
        );
    }
}

/// In a steady wave of one period every node away from sources obeys
/// `Σ neighbours − 4 E = −4 ε sin²(π/P) / S² · E`, whichever way the waves run.
#[test]
fn a_steady_wave_obeys_the_lattice_equation_in_glass_and_outside() {
    let (nx, nz, period) = (60usize, 44usize, 48usize);
    let mut config = free(nx, nz, true, vec![row(18, 14, WaveAxis::Z, 5, 48)]);
    config.eps = vec![Fix128::ONE; nx * nz];
    for z in 12..32 {
        for x in 26..48 {
            config.eps[x + nx * z] = Fix128::from_ratio(9, 4);
        }
    }
    let mut s = Scene::new(&config);
    let a = s.phasors(period, 900, 2);
    let (mut inside, mut outside) = (0, 0);
    let mut worst: f64 = 0.0;
    let mut told_apart: f64 = 0.0;
    for z in 11..34 {
        for x in 11..50 {
            let glass = (27..48).contains(&x) && (13..32).contains(&z);
            let air = !(26..=48).contains(&x) || !(12..=32).contains(&z);
            let driven = x == 18 && (14..19).contains(&z);
            if driven || !(glass || air) {
                continue;
            }
            let at = |x: usize, z: usize| a[x + (nx + 1) * z];
            let e = at(x, z);
            let around = at(x - 1, z)
                .plus(at(x + 1, z))
                .plus(at(x, z - 1))
                .plus(at(x, z + 1));
            let share = |eps: f64| 4.0 - 4.0 * eps * (PI / 48.0).sin().powi(2) / (S * S);
            let eps = if glass { 2.25 } else { 1.0 };
            worst = worst.max(around.minus(e.scaled(share(eps))).size());
            if glass {
                inside += 1;
                told_apart = told_apart.max(around.minus(e.scaled(share(1.0))).size());
            } else {
                outside += 1;
            }
        }
    }
    println!("{inside} nodes in glass, {outside} outside, worst {worst:.2e}, eps left out {told_apart:.2e}");
    assert!(inside > 300 && outside > 300);
    assert!(worst < 1e-4 && told_apart > 1e-2);
}

/// What a slab of `cells` cells of glass does to the lowest mode of a channel of `width`
/// cells: `(r, t)` measured from the waves running both ways on both sides, so what the
/// open edges send back does not matter.
fn slab(width: usize, cells: usize, period: usize, eps: Fix128) -> (Complex, Complex) {
    let k = lattice_channel_k(width, period, 1.0);
    let gap = 2 * width;
    let first = WAVE_FIELD_EDGE + 1;
    let glass = first + gap;
    let nx = glass + cells + gap + WAVE_FIELD_EDGE;
    let mut config = free(
        nx,
        width,
        true,
        vec![row(first, 1, WaveAxis::Z, width - 1, period as i64)],
    );
    config.open_z = false;
    config.eps = vec![Fix128::ONE; nx * width];
    for z in 0..width {
        for x in glass..glass + cells {
            config.eps[x + nx * z] = eps;
        }
    }
    let mut s = Scene::new(&config);
    let a = s.phasors(period, 12 * nx + 4 * period, 2);
    let mode = |x: usize| {
        (0..=width).fold(Complex(0.0, 0.0), |sum, z| {
            sum.plus(a[x + (nx + 1) * z].scaled((PI * z as f64 / width as f64).sin()))
        })
    };
    // E(x) = right e^{-ikx} + left e^{ikx}, from two nodes a quarter wave apart
    let apart = ((PI / 2.0 / k).round() as usize).max(1);
    let split = |x: usize, origin: usize| {
        let (d, w) = (x as f64 - origin as f64, apart as f64);
        let (p, q) = (mode(x), mode(x + apart));
        let (e1, e2) = (Complex::turn(-k * d), Complex::turn(-k * (d + w)));
        let (g1, g2) = (Complex::turn(k * d), Complex::turn(k * (d + w)));
        let det = e1.times(g2).minus(g1.times(e2));
        (
            p.times(g2).minus(g1.times(q)).over(det),
            e1.times(q).minus(p.times(e2)).over(det),
        )
    };
    let (go, back) = split(first + gap / 2, glass);
    let (out, coming) = split(glass + cells + gap / 4, glass + cells);
    // back = r go + t coming, out = t go + r coming
    let det = go.times(go).minus(coming.times(coming));
    (
        back.times(go).minus(out.times(coming)).over(det),
        out.times(go).minus(back.times(coming)).over(det),
    )
}

/// The wave number per cell of the lowest mode of a channel.
fn lattice_channel_k(width: usize, period: usize, eps: f64) -> f64 {
    let left = (PI / period as f64).sin().powi(2) * eps / (S * S);
    let across = (PI / (2.0 * width as f64)).sin().powi(2);
    2.0 * (left - across).sqrt().asin()
}

#[test]
fn a_glass_slab_reflects_what_the_slab_formula_says() {
    // wave of 4/3 of the channel's width, slab of a third of it, eps 9/4
    let mut off = Vec::new();
    for (width, cells, period) in [(24usize, 8usize, 64usize), (48, 16, 128)] {
        let (r, t) = slab(width, cells, period, Fix128::from_ratio(9, 4));
        let free = 2.0 * PI / (S * period as f64);
        let across = PI / width as f64;
        let k = |eps: f64| (eps * free * free - across * across).sqrt();
        let (k0, k1) = (k(1.0), k(2.25));
        let q = 0.5 * (k1 / k0 - k0 / k1) * (k1 * cells as f64).sin();
        let expected = (q * q / (1.0 + q * q)).sqrt();
        let energy = r.size().powi(2) + t.size().powi(2);
        println!(
            "width {width}: |r| {:.5} against {expected:.5}, r² + t² = {energy:.7}",
            r.size()
        );
        assert!((energy - 1.0).abs() < 2e-3, "glass takes nothing");
        off.push((r.size() / expected - 1.0).abs());
    }
    println!("off by {off:?}");
    // second order in the cell size: (k₁)² / 24 = 0.8 % of the phase k₁ d at 24 cells
    assert!(off[0] < 0.03, "{off:?}");
    let order = off[0] / off[1];
    assert!(
        (3.0..5.0).contains(&order),
        "falls by {order}, not fourfold"
    );
}

/// The worst difference within 11 cells of a source in the middle of two fields, over 200
/// steps, as a share of the wave 8 cells from the source.
fn apart(small: &WaveFieldConfig, large: &WaveFieldConfig) -> f64 {
    let mut fields = [small, large].map(|c| {
        let mut c = c.clone();
        c.sources = vec![row(c.nx / 2, c.nz / 2, WaveAxis::X, 1, 20)];
        (Scene::new(&c), c.nx, c.nz)
    });
    let (mut worst, mut scale): (f64, f64) = (0.0, 0.0);
    for _ in 0..200 {
        let [p, q] = fields.each_mut().map(|(s, nx, nz)| {
            s.steps(1);
            let e = s.field();
            let node = |x: usize, z: usize| e[*nx / 2 + x - 11 + (*nx + 1) * (*nz / 2 + z - 11)];
            (0..23 * 23)
                .map(|i| node(i % 23, i / 23))
                .collect::<Vec<_>>()
        });
        scale = scale.max(q[11 + 8 + 23 * 11].abs());
        for (a, b) in p.iter().zip(&q) {
            worst = worst.max((a - b).abs());
        }
    }
    worst / scale
}

#[test]
fn an_open_edge_sends_back_a_ten_thousandth() {
    // 2 ln(1/R) / 10 with R = 1e-5
    let aim = f(theoretical_pml_reflection(
        10,
        Fix128::from_ratio(2303, 1000),
    ));
    assert!((0.5e-5..2e-5).contains(&aim), "{aim}");

    let field = |nx: usize, nz: usize, open_x: bool, open_z: bool| {
        let mut c = free(nx, nz, open_x, Vec::new());
        c.open_z = open_z;
        c
    };
    // too large to answer: a wave of half a cell a step is back from its walls, 76 cells
    // away, at the edge of the window after 2 · 76 / 0.5 − 22 = 282 steps
    let endless = field(152, 152, false, false);
    let limits = [
        ("both", field(44, 44, true, true)),
        ("x", field(44, 152, true, false)),
        ("z", field(152, 44, false, true)),
    ];
    for (name, small) in &limits {
        let worst = apart(small, &endless);
        println!("open {name}: off by {worst:.2e} of the wave");
        // 7.8e-5 in an independent program that has 32 cells to the edge; here there are 12
        assert!(worst < 2e-4, "{name}: {worst:.2e}");
    }
    // open along one axis only: the other two walls send the wave back like those of a
    // guide too long to answer. Its steepest mode, the eighth, meets the edge with
    // cos θ = 0.42 and comes back as R^0.42 = 8e-3
    for (name, small, guide) in [
        (
            "x",
            field(44, 44, true, false),
            field(152, 44, false, false),
        ),
        (
            "z",
            field(44, 44, false, true),
            field(44, 152, false, false),
        ),
    ] {
        let (same, open) = (apart(&small, &guide), apart(&limits[0].1, &guide));
        println!("guide open along {name}: off by {same:.2e}, all open {open:.2e}");
        assert!(same < 8e-3 && open > 0.1, "{name}");
    }
}

#[test]
fn a_cavity_mode_obeys_its_recurrence() {
    // E = sin(πx/nx) sin(2πz/nz): E(n+1) + E(n−1) = (2 − S² λ) E(n),
    // λ = 4 sin²(π/2nx) + 4 sin²(2π/2nz)
    let (nx, nz) = (24usize, 30usize);
    let config = free(nx, nz, false, Vec::new());
    let mut s = Scene::new(&config);
    let mut state = s.payload();
    let len = 16 * ((nx + 1) * (nz + 1) + (nx + 1) * nz + nx * (nz + 1));
    assert_eq!(state.len(), HEAD + len, "Ez, Hx and Hy");
    for x in 0..=nx {
        for z in 0..=nz {
            let e = (PI * x as f64 / nx as f64).sin() * (2.0 * PI * z as f64 / nz as f64).sin();
            put(
                &mut state,
                HEAD + 16 * (z + (nz + 1) * x),
                Fix128::from_f64(e),
            );
        }
    }
    s.with(|w| {
        w.check_state(&state).expect("a field at rest");
        w.read_state(&state);
    });
    let lambda = 4.0 * (PI / 48.0).sin().powi(2) + 4.0 * (2.0 * PI / 60.0).sin().powi(2);
    let at = 12 + (nx + 1) * 7;
    let mut e = vec![s.field()[at]];
    for _ in 0..400 {
        s.steps(1);
        e.push(s.field()[at]);
    }
    let mut worst: f64 = 0.0;
    for w in e.windows(3).skip(1) {
        worst = worst.max((w[2] + w[0] - (2.0 - S * S * lambda) * w[1]).abs());
    }
    let (top, bottom) = e
        .iter()
        .fold((0.0f64, 0.0f64), |(a, b), &x| (a.max(x), b.min(x)));
    println!("recurrence off by {worst:.2e}, between {bottom:.4} and {top:.4}");
    assert!(worst < 1e-12 && top > 0.9 && bottom < -0.9);
}

fn put(state: &mut [u8], at: usize, x: Fix128) {
    state[at..at + 8].copy_from_slice(&x.hi.to_le_bytes());
    state[at + 8..at + 16].copy_from_slice(&x.lo.to_le_bytes());
}

fn number(state: &[u8], at: usize) -> u64 {
    u64::from_le_bytes(state[at..at + 8].try_into().expect("eight bytes"))
}

#[test]
fn a_metal_wall_stops_the_wave() {
    let (nx, nz) = (60usize, 24usize);
    let source = || vec![row(14, 1, WaveAxis::Z, 23, 40)];
    let through = |sigma: i64| {
        let mut config = free(nx, nz, true, source());
        config.open_z = false;
        config.sigma = vec![Fix128::ZERO; nx * nz];
        for z in 0..nz {
            for x in 30..33 {
                config.sigma[x + nx * z] = Fix128::from_int(sigma);
            }
        }
        let a = Scene::new(&config).phasors(40, 600, 1);
        a[42 + (nx + 1) * 12].size()
    };
    let (open, shut) = (through(0), through(1000));
    println!("behind the wall {shut:.2e}, without it {open:.2e}");
    assert!(open > 0.1 && shut < 1e-2 * open);
}

#[test]
fn the_clock_takes_any_frame_and_loses_nothing() {
    let config = free(24, 26, true, vec![row(12, 12, WaveAxis::X, 2, 20)]);
    let frames: [(&str, Vec<Fix128>); 4] = [
        ("60 a second", vec![Fix128::from_ratio(1, 60); 150]),
        ("50 a second", vec![Fix128::from_ratio(1, 50); 120]),
        ("240 a second", vec![Fix128::from_ratio(1, 240); 600]),
        (
            "uneven",
            (0..140)
                .map(|n: i64| Fix128::from_ratio(3 + (n * n) % 31, 1000))
                .collect(),
        ),
    ];
    // the field after every number of lattice steps, once for all
    let mut steady = Scene::new(&config);
    let mut fields = vec![steady.with(|w| w.grid().clone())];
    for _ in 0..200 {
        steady.steps(1);
        fields.push(steady.with(|w| w.grid().clone()));
    }
    for substeps in [1usize, 5] {
        for (name, frames) in &frames {
            let mut s = Scene::new(&config);
            s.world.config.substeps = substeps;
            let mut sum: i128 = 0;
            for &dt in frames {
                s.step(dt);
                sum += raw(dt);
                let n = sum / raw(tau());
                let (steps, owed, same) = s.with(|w| {
                    let at = usize::try_from(w.steps()).expect("few steps");
                    (w.steps(), w.owed(), *w.grid() == fields[at])
                });
                assert_eq!(i128::from(steps), n, "{name}");
                assert_eq!(raw(owed), sum - n * raw(tau()), "{name}: owed");
                assert!(same, "{name}: the field after {steps} lattice steps");
            }
            assert!(sum / raw(tau()) > 100, "{name} ran");
        }
    }
}

#[test]
fn a_frame_past_the_limit_is_refused_whole() {
    let config = free(24, 24, true, vec![row(12, 12, WaveAxis::X, 1, 20)]);
    let mut world = PhysicsWorld::new(PhysicsConfig::default());
    let field = WaveFieldParticipant::new(&config)
        .expect("field")
        .with_step_limit(4);
    world.add_participant_typed(field).expect("register");
    world
        .step(tau() * Fix128::from_int(4))
        .expect("four are allowed");
    let state = |w: &mut PhysicsWorld| {
        w.clear_fault();
        w.with_participant_mut::<WaveFieldParticipant, _>(0, |p| payload(p))
            .expect("field")
    };
    let before = state(&mut world);
    for dt in [tau() * Fix128::from_int(5), Fix128::from_int(1 << 40)] {
        assert!(world.step(dt).is_err());
        assert!(matches!(
            world.fault(),
            Some(WorldFault::Participant {
                fault: ParticipantFault::OutOfRange,
                ..
            })
        ));
        assert_eq!(state(&mut world), before);
    }
    world.step(tau()).expect("and the next frame runs");

    let w = WaveFieldParticipant::new(&config).expect("field");
    assert_eq!(w.steps_due(tau() * Fix128::from_int(7)), Some(7));
    assert_eq!(w.steps_due(Fix128::ZERO), Some(0));
    assert_eq!(w.steps_due(-tau()), None);
    assert_eq!(
        w.steps_due(Fix128::from_raw(i64::MAX, u64::MAX)),
        None,
        "the quotient saturates"
    );
}

#[test]
fn crossing_sources_add_up_and_the_phase_is_exact() {
    let single = |sources: Vec<WaveSource>| {
        let mut s = Scene::new(&free(40, 36, true, sources));
        s.steps(150);
        s.field()
    };
    let (p, q) = (
        row(12, 18, WaveAxis::X, 14, 24),
        row(20, 12, WaveAxis::Z, 12, 36),
    );
    let (a, b, both) = (single(vec![p]), single(vec![q]), single(vec![p, q]));
    let mut worst: f64 = 0.0;
    for ((x, y), z) in a.iter().zip(&b).zip(&both) {
        worst = worst.max((x + y - z).abs());
    }
    let size = |v: &[f64]| v.iter().fold(0.0f64, |m, x| m.max(x.abs()));
    println!(
        "sum off by {worst:.2e}, fields {:.3} and {:.3}",
        size(&a),
        size(&b)
    );
    // a rounding of 2⁻⁶⁴ a product, a few dozen products a node and step
    assert!(worst < 1e-14 && size(&a) > 0.1 && size(&b) > 0.1);

    // phase: 2⁶⁴ τ / period to the nearest whole number, times the steps, in u128
    let mut config = free(24, 24, true, vec![row(12, 12, WaveAxis::X, 1, 17)]);
    config.sources[0].period = tau() * Fix128::from_ratio(1717, 100);
    let period = raw(config.sources[0].period);
    let mut s = Scene::new(&config);
    s.steps(1000);
    // 2⁶⁴ τ / period with τ < 2⁻⁵ in units of 2⁻⁶⁴: the shifted τ fits in 123 bits
    let turn = ((raw(tau()) << 64) + period / 2) / period;
    let expected = (turn as u128 * 1000) as u64;
    assert_eq!(number(&s.payload(), HEAD), expected);
    assert!(
        turn as u128 * 1000 > 1 << 65,
        "it went round more than once"
    );
}

#[test]
fn a_new_amplitude_comes_in_over_two_turns() {
    let config = free(44, 44, true, vec![row(22, 22, WaveAxis::X, 1, 20)]);
    let size = |s: &mut Scene| s.phasors(20, 0, 1)[30 + 45 * 22].size();
    let mut s = Scene::new(&config);
    s.steps(200);
    let full = size(&mut s);
    // the same values change nothing, however often they are given
    let mut twin = Scene::new(&config);
    for _ in 0..220 {
        twin.with(|w| w.drive(0, Fix128::ONE, tau() * Fix128::from_int(20)))
            .expect("drive");
        twin.steps(1);
    }
    assert_eq!(twin.payload(), s.payload());

    s.with(|w| w.drive(0, Fix128::from_ratio(1, 4), tau() * Fix128::from_int(20)))
        .expect("drive");
    // half way through the ramp the amplitude is half way: (1 + 1/4) / 2
    s.steps(20);
    let state = s.payload();
    let part = |at: usize| Fix128 {
        hi: number(&state, at) as i64,
        lo: number(&state, at + 8),
    };
    assert!((f(part(HEAD + 24)) - 1.0).abs() < 1e-15, "runs from 1");
    assert_eq!(part(HEAD + 40), Fix128::from_ratio(1, 4), "to 1/4");
    assert!((f(part(HEAD + 56)) - 1.0).abs() < 1e-15, "one turn on");
    s.steps(180);
    let quarter = size(&mut s);
    println!("{full:.6} and {quarter:.6}");
    assert!((quarter / full - 0.25).abs() < 1e-3);
    // a second change in mid-ramp starts from where the first one is
    s.with(|w| w.drive(0, Fix128::ONE, tau() * Fix128::from_int(20)))
        .expect("drive");
    s.steps(20);
    s.with(|w| w.drive(0, Fix128::ZERO, tau() * Fix128::from_int(20)))
        .expect("drive");
    let state = s.payload();
    let from = f(Fix128 {
        hi: number(&state, HEAD + 24) as i64,
        lo: number(&state, HEAD + 32),
    });
    assert!((from - 0.625).abs() < 1e-15, "{from}");
    s.steps(400);
    assert!(size(&mut s) < 1e-3 * full, "and dies away");
    // the period: the phase goes on, only its rate changes
    let before = number(&s.payload(), HEAD);
    s.with(|w| w.drive(0, Fix128::ZERO, tau() * Fix128::from_int(32)))
        .expect("drive");
    assert_eq!(number(&s.payload(), HEAD), before);
    s.steps(1);
    assert_eq!(number(&s.payload(), HEAD), before.wrapping_add(1 << 59));
}

/// A field with everything in it and no argument at its plainest value.
fn mixed() -> WaveFieldConfig {
    let (nx, nz) = (40usize, 34usize);
    let mut config = free(
        nx,
        nz,
        true,
        vec![
            row(12, 14, WaveAxis::Z, 5, 40),
            WaveSource {
                amplitude: Fix128::from_ratio(-3, 5),
                ..row(14, 21, WaveAxis::X, 4, 52)
            },
        ],
    );
    config.cell = Fix128::from_ratio(1, 20);
    config.speed = Fix128::from_int(6);
    for s in &mut config.sources {
        s.period = s.period * Fix128::from_ratio(1, 4);
    }
    config.open_z = false;
    config.eps = vec![Fix128::ONE; nx * nz];
    config.sigma = vec![Fix128::ZERO; nx * nz];
    for z in 6..24 {
        for x in 20..26 {
            config.eps[x + nx * z] = Fix128::from_ratio(9, 4);
        }
    }
    for z in 10..14 {
        config.sigma[28 + nx * z] = Fix128::from_int(1000);
    }
    config
}

#[test]
fn a_restored_field_runs_on_bit_for_bit() {
    let frame = Fix128::from_ratio(1, 50);
    let mut a = Scene::new(&mixed());
    for _ in 0..9 {
        a.step(frame);
    }
    a.with(|w| w.drive(1, Fix128::from_ratio(1, 3), Fix128::from_ratio(1, 6)))
        .expect("drive");
    for _ in 0..3 {
        a.step(frame);
    }
    let state = a.payload();
    let ramp = f(Fix128 {
        hi: number(&state, HEAD + SOURCE + 56) as i64,
        lo: number(&state, HEAD + SOURCE + 64),
    });
    assert!(ramp > 0.1 && ramp < 1.9, "in mid-ramp: {ramp}");
    assert!(!a.with(|w| w.owed()).is_zero(), "with time owed");
    let snap = a.world.snapshot_world();
    let mut b = Scene::new(&mixed());
    b.world.restore_world(&snap).expect("restore");
    assert_eq!(b.payload(), state);
    for _ in 0..40 {
        a.step(frame);
        b.step(frame);
        assert_eq!(a.world.snapshot_world(), b.world.snapshot_world());
    }
    assert!(a.with(|w| w.grid().max_abs_field()) > Fix128::from_ratio(1, 100));
}

#[test]
fn a_field_ends_on_the_pinned_digest() {
    let mut s = Scene::new(&mixed());
    for _ in 0..60 {
        s.step(Fix128::from_ratio(1, 50));
    }
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for b in s.payload() {
        h = (h ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01b3);
    }
    println!("payload digest {h:#018x}");
    assert_eq!(h, 0xef50_8672_1424_4c8e, "{h:#018x}");
}

#[test]
fn every_setting_is_in_the_digest() {
    let of = |c: &WaveFieldConfig| {
        number(
            &payload(&WaveFieldParticipant::new(c).expect("within the limits")),
            4,
        )
    };
    type Change = fn(&mut WaveFieldConfig);
    let changes: [(&str, Change); 14] = [
        ("cell", |c| c.cell = Fix128::from_ratio(1, 21)),
        ("speed", |c| c.speed = Fix128::from_ratio(61, 10)),
        ("cell and speed alike", |c| {
            c.cell = c.cell.double();
            c.speed = c.speed.double();
        }),
        ("open_x", |c| c.open_x = false),
        ("open_z", |c| {
            c.open_z = true;
            for z in 0..10 {
                for x in 0..40 {
                    c.eps[x + 40 * z] = Fix128::ONE;
                }
            }
        }),
        ("eps of a cell", |c| {
            c.eps[22 + 40 * 9] = Fix128::from_int(2)
        }),
        ("sigma of a cell", |c| {
            c.sigma[28 + 40 * 11] = Fix128::from_int(999)
        }),
        ("source x", |c| c.sources[0].x = 13),
        ("source z", |c| c.sources[0].z = 15),
        ("source direction", |c| c.sources[1].along = WaveAxis::Z),
        ("source nodes", |c| c.sources[1].nodes = 5),
        ("order of the sources", |c| c.sources.swap(0, 1)),
        ("a source fewer", |c| {
            c.sources.pop();
        }),
        ("sides exchanged", |c| {
            (c.nx, c.nz) = (34, 40);
            c.eps.clear();
            c.sigma.clear();
        }),
    ];
    let own = mixed();
    let digest = of(&own);
    let mut seen = vec![digest];
    let mut s = Scene::new(&own);
    s.steps(20);
    let (state, snap) = (s.payload(), s.world.snapshot_world());
    for (name, change) in changes {
        let mut c = own.clone();
        change(&mut c);
        let d = of(&c);
        assert!(!seen.contains(&d), "{name}");
        seen.push(d);
        let mut other = Scene::new(&c);
        assert!(other.with(|w| w.check_state(&state)).is_err(), "{name}");
        let before = other.world.snapshot_world();
        assert!(
            matches!(
                other.world.restore_world(&snap),
                Err(WorldSnapshotError::ParticipantState { index: 0, .. })
            ),
            "{name}"
        );
        assert_eq!(other.world.snapshot_world(), before, "{name}");
    }
    // lists that say what an empty list says
    let mut spelled = free(24, 24, false, Vec::new());
    let plain = of(&spelled);
    spelled.eps = vec![Fix128::ONE; 576];
    spelled.sigma = vec![Fix128::ZERO; 576];
    assert_eq!(of(&spelled), plain);
    // amplitude and period are state, not setting
    let mut c = own.clone();
    c.sources[0].amplitude = Fix128::from_ratio(1, 2);
    c.sources[1].period = Fix128::from_ratio(1, 4);
    assert_eq!(of(&c), digest);
}

#[test]
fn a_damaged_state_is_refused() {
    let mut s = Scene::new(&mixed());
    s.steps(30);
    let good = s.payload();
    let w = WaveFieldParticipant::new(&mixed()).expect("field");
    w.check_state(&good).expect("its own state");
    let most = Fix128::from_int(1 << 40);
    let past = most + Fix128::from_raw(0, 1);
    let fields = HEAD + 2 * SOURCE;
    let last = good.len() - 16;
    let step = w.lattice_step();
    let bit = Fix128::from_raw(0, 1);
    let long = step * Fix128::from_int(1 << 20);
    // 16 √(9/4) = 24 lattice steps
    let short = step * Fix128::from_int(24);
    // (name, place, the last value taken, the first one refused)
    let limits = [
        ("owed", 20, step - bit, step),
        ("owed below", 20, Fix128::ZERO, -bit),
        (
            "period",
            HEAD + 8,
            short,
            short - Fix128::from_raw(0, 1 << 24),
        ),
        // the ends of the period leave a 2⁻⁴⁰ part to rounding, a 2⁻³⁰ part is past them
        (
            "long period",
            HEAD + 8,
            long + bit,
            long + long * Fix128::from_raw(0, 1 << 34),
        ),
        ("period 0", HEAD + 8, short, Fix128::ZERO),
        ("old amplitude", HEAD + 24, Fix128::ONE, Fix128::ONE + bit),
        (
            "new amplitude",
            HEAD + SOURCE + 40,
            -Fix128::ONE,
            -Fix128::ONE - bit,
        ),
        (
            "ramp",
            HEAD + 56,
            Fix128::from_int(2),
            Fix128::from_int(2) + bit,
        ),
        ("ramp below", HEAD + SOURCE + 56, Fix128::ZERO, -bit),
        ("first field value", fields, most, past),
        ("last split half", last, -most, -past),
        (
            "a value of 2^62",
            fields + 160,
            Fix128::ZERO,
            Fix128::from_int(1 << 62),
        ),
        (
            "the lowest number",
            fields + 320,
            Fix128::ZERO,
            Fix128::from_raw(i64::MIN, 0),
        ),
    ];
    let keep = |bad: &[u8], name: &str| {
        assert!(w.check_state(bad).is_err(), "{name} must be refused");
        let mut kept = w.clone();
        kept.read_state(bad);
        assert_eq!(payload(&kept), payload(&w), "{name} was read");
    };
    for (name, at, taken, refused) in limits {
        let mut b = good.clone();
        put(&mut b, at, taken);
        assert_eq!(w.check_state(&b), Ok(()), "{name} at its limit");
        put(&mut b, at, refused);
        assert_eq!(w.check_state(&b), Err(StateError::InvalidValue), "{name}");
        keep(&b, name);
    }
    let mut version = good.clone();
    version[0] = 2;
    keep(&version, "version");
    keep(&good[..good.len() - 1], "a byte short");
    keep(&[], "nothing");
    keep(&[&good[..], &[0]].concat(), "a byte long");
}

#[test]
fn what_is_outside_the_limits_is_refused_by_name() {
    let plain = || free(40, 40, true, vec![row(20, 20, WaveAxis::X, 1, 20)]);
    let refused = |change: &dyn Fn(&mut WaveFieldConfig)| {
        let mut c = plain();
        change(&mut c);
        WaveFieldParticipant::new(&c)
            .map(|_| ())
            .expect_err("must be refused")
    };
    let accepted = |change: &dyn Fn(&mut WaveFieldConfig)| {
        let mut c = plain();
        change(&mut c);
        WaveFieldParticipant::new(&c).map(|_| ())
    };
    let bit = Fix128::from_raw(0, 1);
    let int = Fix128::from_int;
    let source = 0;

    for (nx, nz) in [
        (WAVE_FIELD_MIN_SIDE - 1, 40),
        (40, WAVE_FIELD_MIN_SIDE - 1),
        (0, 40),
        (WAVE_FIELD_MAX_SIDE + 1, 40),
        (40, usize::MAX),
        (4096, 4096),
        (1025, 1024),
    ] {
        assert_eq!(
            refused(&|c| (c.nx, c.nz) = (nx, nz)),
            WaveFieldError::Size,
            "{nx} x {nz}"
        );
    }
    assert_eq!(
        accepted(&|c| (c.nx, c.nz) = (24, 41)),
        Err(WaveFieldError::SourcePlace { source })
    );
    assert_eq!(
        accepted(&|c| {
            (c.nx, c.nz) = (WAVE_FIELD_MIN_SIDE, WAVE_FIELD_MIN_SIDE);
            c.sources.clear();
        }),
        Ok(())
    );

    for (cell, speed) in [
        (Fix128::ZERO, int(30)),
        (int(1), Fix128::ZERO),
        (int(-1), int(30)),
        (int(1), int(-30)),
        (int(1) + bit, Fix128::from_ratio(1, 2)),
        (int(1), int((1 << 19) + 1)),
        (int(1 << 62), int(1 << 62)),
    ] {
        assert_eq!(
            refused(&|c| (c.cell, c.speed) = (cell, speed)),
            WaveFieldError::LatticeStep
        );
    }
    // τ = 1 s and τ = 2⁻²⁰ s, the period with them
    for (speed, step) in [
        (Fix128::from_ratio(1, 2), int(1)),
        (int(1 << 19), Fix128::from_ratio(1, 1 << 20)),
    ] {
        assert_eq!(
            accepted(&|c| {
                c.speed = speed;
                c.sources[0].period = step * int(20);
            }),
            Ok(())
        );
    }

    for len in [1usize, 1599, 1601] {
        assert_eq!(
            refused(&|c| c.eps = vec![int(1); len]),
            WaveFieldError::CellCount
        );
        assert_eq!(
            refused(&|c| c.sigma = vec![int(0); len]),
            WaveFieldError::CellCount
        );
    }
    let glass = |x: usize, z: usize, eps: Fix128| {
        move |c: &mut WaveFieldConfig| {
            c.eps = vec![int(1); 1600];
            c.eps[x + 40 * z] = eps;
            c.sources[0].period = tau() * int(64);
        }
    };
    let metal = |x: usize, z: usize, sigma: Fix128| {
        move |c: &mut WaveFieldConfig| {
            c.sigma = vec![int(0); 1600];
            c.sigma[x + 40 * z] = sigma;
        }
    };
    for eps in [int(1) - bit, int(16) + bit, int(0), int(-4), int(1 << 62)] {
        assert_eq!(
            refused(&glass(17, 12, eps)),
            WaveFieldError::Permittivity { x: 17, z: 12 }
        );
    }
    for sigma in [-bit, int(1000) + bit, int(1 << 62)] {
        assert_eq!(
            refused(&metal(17, 12, sigma)),
            WaveFieldError::Conductivity { x: 17, z: 12 }
        );
    }
    assert_eq!(accepted(&glass(17, 12, int(16))), Ok(()));
    assert_eq!(accepted(&metal(17, 12, int(1000))), Ok(()));
    for (x, z) in [(9, 20), (30, 20), (20, 9), (20, 30), (0, 0), (39, 39)] {
        assert_eq!(
            refused(&glass(x, z, int(2))),
            WaveFieldError::CellInEdge { x, z }
        );
        assert_eq!(
            refused(&metal(x, z, int(2))),
            WaveFieldError::CellInEdge { x, z }
        );
    }
    for (x, z) in [(10, 10), (29, 29), (10, 29), (29, 10)] {
        assert_eq!(accepted(&glass(x, z, int(2))), Ok(()));
        assert_eq!(accepted(&metal(x, z, int(2))), Ok(()));
    }

    assert_eq!(
        refused(&|c| c.sources = vec![c.sources[0]; WAVE_FIELD_MAX_SOURCES + 1]),
        WaveFieldError::SourceCount
    );
    assert_eq!(
        accepted(&|c| c.sources = vec![c.sources[0]; WAVE_FIELD_MAX_SOURCES]),
        Ok(())
    );
    let place = |x: usize, z: usize, along: WaveAxis, nodes: usize, open: bool| {
        move |c: &mut WaveFieldConfig| {
            (c.open_x, c.open_z) = (open, open);
            c.sources.push(row(x, z, along, nodes, 20));
        }
    };
    let second = WaveFieldError::SourcePlace { source: 1 };
    for (x, z, along, nodes) in [
        (9, 20, WaveAxis::X, 2),
        (20, 9, WaveAxis::Z, 2),
        (30, 20, WaveAxis::X, 2),
        (20, 30, WaveAxis::Z, 2),
        (31, 20, WaveAxis::Z, 1),
        (20, 20, WaveAxis::X, 0),
        (20, 20, WaveAxis::X, usize::MAX),
        (usize::MAX, 20, WaveAxis::X, 2),
    ] {
        assert_eq!(
            refused(&place(x, z, along, nodes, true)),
            second,
            "{x} {z} {nodes}"
        );
    }
    assert_eq!(accepted(&place(10, 10, WaveAxis::X, 21, true)), Ok(()));
    assert_eq!(accepted(&place(30, 10, WaveAxis::Z, 21, true)), Ok(()));
    assert_eq!(refused(&place(0, 20, WaveAxis::X, 1, false)), second);
    assert_eq!(refused(&place(1, 20, WaveAxis::X, 40, false)), second);
    assert_eq!(accepted(&place(1, 39, WaveAxis::X, 39, false)), Ok(()));

    for a in [int(1) + bit, -int(1) - bit, int(1 << 62)] {
        assert_eq!(
            refused(&|c| c.sources[0].amplitude = a),
            WaveFieldError::Amplitude { source }
        );
    }
    for p in [
        int(0),
        int(-1),
        tau() * int(15),
        tau() * int((1 << 20) + 1),
        int(1 << 62),
    ] {
        assert_eq!(
            refused(&|c| c.sources[0].period = p),
            WaveFieldError::Period { source }
        );
    }
    assert_eq!(accepted(&|c| c.sources[0].period = tau() * int(16)), Ok(()));
    // in glass the wave is shorter: eps 4 asks for 32 lattice steps
    for (steps, fits) in [(31, false), (32, true)] {
        let r = accepted(&|c| {
            glass(17, 12, int(4))(c);
            c.sources[0].period = tau() * int(steps);
        });
        assert_eq!(r.is_ok(), fits, "{steps}");
    }

    // driving: the same limits, and the source stays as it was
    let mut w = WaveFieldParticipant::new(&plain()).expect("field");
    let before = payload(&w);
    let period = tau() * int(20);
    assert_eq!(
        w.drive(1, int(1), period),
        Err(WaveFieldError::NoSuchSource { source: 1 })
    );
    assert_eq!(
        w.drive(0, int(1) + bit, period),
        Err(WaveFieldError::Amplitude { source })
    );
    assert_eq!(
        w.drive(0, int(0), tau() * int(15)),
        Err(WaveFieldError::Period { source })
    );
    assert_eq!(payload(&w), before);
    assert_eq!(w.kind(), WAVE_FIELD_PARTICIPANT_KIND);
    assert_eq!(w.field(41, 0), None);
    assert_eq!(w.field(0, 41), None);
    assert_eq!(
        w.field(40, 40),
        Some(w.grid().get(Component::Ez, 40, 40, 0))
    );
    assert!(WaveFieldError::CellInEdge { x: 3, z: 5 }
        .to_string()
        .contains("(3, 5)"));
}
