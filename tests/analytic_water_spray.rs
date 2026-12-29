//! Oracles for the water spray (`water_spray`): a parcel flies the closed-form parabola
//! without drag and falls at the terminal speed `√(g/k)` with it, the brink of a free
//! overfall stands at `0.715 h_c` (Rouse 1936) and leaves at `u_b = q / h_b`, the cube root
//! is exact on cubes, a nappe from a film lands where the closed-form throw puts it, water is
//! conserved to the last quantum across the films and the spray (each coupling hands its
//! water over exactly one substep later), a parcel past every film goes to the floor or out of
//! the box, a rewound run and a rerun are bit identical, the order the parcels are visited
//! does not change the state, and a tampered payload or a degenerate input is refused.
//!
//! Every expected value comes from a closed form evaluated here in `f64` or from a ledger
//! written independently of the stepping code; none is taken from a run of the spray.

use alice_physics_core::water_film::{
    metres_to_quanta, FilmBed, FilmBuildError, FilmConfig, FilmEdge, FilmScheme, FilmSprayPorts,
    WaterFilm,
};
use alice_physics_core::water_spray::{
    advance_parcel, brink_state, cbrt, release_interval, Parcel, SprayBoundError, SprayBuildError,
    SprayConfig, SpraySource, SprayTarget, WaterSpray,
};
use alice_physics_core::world_participant::{
    FieldLayout, FieldMode, Participant, PortId, StateError,
};
use alice_physics_core::{Fix128, PhysicsConfig, PhysicsWorld, Vec3Fix};

/// One depth quantum in metres (`2⁻³²`, exact in f64).
const QUANTUM_M: f64 = 1.0 / 4_294_967_296.0;
/// Standard gravity (m/s²), as the spray's preset has it.
const G: f64 = 9.80665;
/// Cell side of every film here (m).
const CELL_M: f64 = 0.01;
/// The substep: 1/240 s (one world step, one substep).
const H_DEN: i64 = 240;
/// The time between two parcels of a face is `1 / T_DEN` s.
const T_DEN: i64 = 60;
/// Bed of the upper film (m) and its initial water depth (mm).
const UPPER_BED_MM: i64 = 300;
const UPPER_DEPTH_MM: i64 = 5;
/// Initial still water on the target film (mm).
const TARGET_DEPTH_MM: i64 = 2;
/// The target film: `N × N` cells from the origin.
const N: usize = 40;

fn mm(v: i64) -> Fix128 {
    Fix128::from_ratio(v, 1000)
}

fn h() -> Fix128 {
    Fix128::from_ratio(1, H_DEN)
}

fn ports(base: u32) -> FilmSprayPorts {
    FilmSprayPorts {
        emit: PortId::new(base),
        surface: PortId::new(base + 1),
        land: PortId::new(base + 2),
    }
}

/// The spray's air with drag off (`C_d = 0`), the floor 1 m below the target and a box
/// reaching 1 m past it on every side.
fn still_air() -> SprayConfig {
    let mut c = SprayConfig::water_in_air(
        mm(1),
        -Fix128::ONE,
        [-Fix128::ONE, -Fix128::from_int(2), -Fix128::ONE],
        [
            Fix128::from_ratio(14, 10),
            Fix128::ONE,
            Fix128::from_ratio(14, 10),
        ],
    );
    c.drag_coefficient = Fix128::ZERO;
    c
}

/// One open cell, its bed `UPPER_BED_MM` up, centred over the target, holding
/// `UPPER_DEPTH_MM` of water: it spills over its four faces.
fn upper_film() -> WaterFilm {
    let bed = FilmBed::from_heights(1, 1, mm(10), (mm(195), mm(195)), &[mm(UPPER_BED_MM)], 1)
        .expect("bed");
    let mut f = WaterFilm::new(
        FilmConfig::water(FilmScheme::DiffusionWave, FilmEdge::Open),
        bed,
    )
    .expect("film");
    assert!(f.set_initial_depth(0, 0, metres_to_quanta(mm(UPPER_DEPTH_MM))));
    f.with_spray_ports(ports(10)).expect("ports")
}

/// A flat `N × N` film at height 0 holding `TARGET_DEPTH_MM` of still water, closed or
/// open at its edges.
fn target_film(edge: FilmEdge) -> WaterFilm {
    let heights = vec![Fix128::ZERO; N * N];
    let bed = FilmBed::from_heights(N, N, mm(10), (Fix128::ZERO, Fix128::ZERO), &heights, 1)
        .expect("bed");
    let mut f =
        WaterFilm::new(FilmConfig::water(FilmScheme::DiffusionWave, edge), bed).expect("film");
    let d = metres_to_quanta(mm(TARGET_DEPTH_MM));
    for k in 0..N {
        for i in 0..N {
            assert!(f.set_initial_depth(i, k, d));
        }
    }
    f.with_spray_ports(ports(20)).expect("ports")
}

/// The world of the upper film (participant 0), the target film (1) and the spray (2), one
/// substep per step. The open target spills too, so it is a source as well.
fn scene(target_edge: FilmEdge, reverse: bool) -> PhysicsWorld {
    let mut w = PhysicsWorld::new(PhysicsConfig {
        gravity: Vec3Fix::new(Fix128::ZERO, g_neg(), Fix128::ZERO),
        substeps: 1,
        ..PhysicsConfig::default()
    });
    let upper = upper_film();
    let target = target_film(target_edge);
    let ch = |count| FieldLayout::Channels { count };
    let up = ports(10);
    w.declare_field(up.emit, ch(upper.edge_faces().len()), FieldMode::Replace)
        .expect("emit");
    w.declare_field(up.surface, ch(2), FieldMode::Replace)
        .expect("surface");
    w.declare_field(up.land, ch(1), FieldMode::Sum)
        .expect("land");
    let tp = ports(20);
    if !target.edge_faces().is_empty() {
        w.declare_field(tp.emit, ch(target.edge_faces().len()), FieldMode::Replace)
            .expect("emit");
    }
    w.declare_field(tp.surface, ch(2 * N * N), FieldMode::Replace)
        .expect("surface");
    w.declare_field(tp.land, ch(N * N), FieldMode::Sum)
        .expect("land");
    let mut sources = vec![SpraySource::from_film(&upper, up)];
    if !target.edge_faces().is_empty() {
        sources.push(SpraySource::from_film(&target, tp));
    }
    let targets = vec![SprayTarget::from_film(&target, tp)];
    let mut spray = WaterSpray::new(still_air(), sources, targets).expect("spray");
    spray.set_reverse_order(reverse);
    w.add_participant(Box::new(upper)).expect("upper");
    w.add_participant(Box::new(target)).expect("target");
    w.add_participant(Box::new(spray)).expect("spray");
    w
}

/// The world's gravity along y (m/s²).
fn g_neg() -> Fix128 {
    -Fix128::from_ratio(980_665, 100_000)
}

fn i64_at(b: &[u8], at: usize) -> i64 {
    i64::from_le_bytes(b[at..at + 8].try_into().expect("8 bytes"))
}

fn f64_at(b: &[u8], at: usize) -> f64 {
    let hi = i64_at(b, at);
    let lo = u64::from_le_bytes(b[at + 8..at + 16].try_into().expect("8 bytes"));
    Fix128::from_raw(hi, lo).to_f64()
}

/// The film's ledger read from its state: (initial, deposits, outflow, held).
fn film_ledger(state: &[u8]) -> (i64, i64, i64, i64) {
    // header: version 4, digest 8, generation 8, steps 8, carries 2·16, then the ledger
    let at = 4 + 8 + 8 + 8 + 32;
    let cells = (state.len() - 112) / 20;
    let held = (0..cells).map(|c| i64_at(state, 112 + c * 20)).sum();
    (
        i64_at(state, at),
        i64_at(state, at + 16),
        i64_at(state, at + 32),
        held,
    )
}

/// The spray's ledger and parcels read from its state.
struct SprayView {
    emitted: i64,
    landed: i64,
    floor: i64,
    escaped: i64,
    parcels: Vec<([f64; 3], [f64; 3], i64)>,
    /// Clock (s) and gathered water of every open face.
    faces: Vec<(f64, i64)>,
}

impl SprayView {
    fn gathered(&self) -> i64 {
        self.faces.iter().map(|f| f.1).sum()
    }
}

fn spray_view(state: &[u8]) -> SprayView {
    let n = u32::from_le_bytes(state[52..56].try_into().expect("4 bytes")) as usize;
    let faces = (56 + n * 104..state.len())
        .step_by(24)
        .map(|at| (f64_at(state, at), i64_at(state, at + 16)))
        .collect();
    let parcels = (0..n)
        .map(|i| {
            let at = 56 + i * 104;
            let f = |j: usize| f64_at(state, at + 16 * j);
            (
                [f(0), f(1), f(2)],
                [f(3), f(4), f(5)],
                i64_at(state, at + 96),
            )
        })
        .collect();
    SprayView {
        emitted: i64_at(state, 20),
        landed: i64_at(state, 28),
        floor: i64_at(state, 36),
        escaped: i64_at(state, 44),
        parcels,
        faces,
    }
}

/// The real cube root in `f64` by bisection (a reference independent of the spray's
/// Newton iteration and of the platform libm): 200 halvings of `[0, max(a, 1)]`.
fn cbrt_f64(a: f64) -> f64 {
    let (mut lo, mut hi) = (0.0f64, a.max(1.0));
    for _ in 0..200 {
        let mid = 0.5 * (lo + hi);
        if mid * mid * mid <= a {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    lo
}

/// The closed-form brink of `e` quanta leaving a face of side `CELL_M` in the time `t`:
/// `(q, h_c, h_b, u_b)`.
fn brink_f64(e: i64, t: f64) -> (f64, f64, f64, f64) {
    brink_of(e as f64 * QUANTUM_M * CELL_M / t)
}

/// The closed-form brink of a discharge `q` per unit width: `(q, h_c, h_b, u_b)`.
fn brink_of(q: f64) -> (f64, f64, f64, f64) {
    let hc = cbrt_f64(q * q / G);
    let hb = 0.715 * hc;
    (q, hc, hb, q / hb)
}

/// oracle: the parabola. Without drag, `x(t) = x₀ + v₀ t`, `y(t) = y₀ + v_y t − g t²/2`
/// exactly; the semi-implicit step reproduces it at every substep. The step's arithmetic is
/// [`Fix128`] (`2⁻⁶⁴` per operation, a few operations per substep), so 400 substeps stay
/// within 10⁻¹² m of the closed form; a one-substep error in the drop would be
/// `g h² ≈ 1.7·10⁻⁴` m, eight orders larger. Halving the substep lands on the same points.
#[test]
fn a_parcel_flies_the_closed_form_parabola() {
    let g = Fix128::from_ratio(980_665, 100_000);
    let start = Parcel {
        pos: [Fix128::ZERO, Fix128::from_int(2), mm(50)],
        vel: [
            Fix128::from_ratio(3, 10),
            Fix128::from_ratio(5, 10),
            -mm(200),
        ],
        quanta: 7,
    };
    let (x0, y0, z0) = (0.0, 2.0, 0.05);
    let (vx, vy, vz) = (0.3, 0.5, -0.2);
    let hf = 1.0 / H_DEN as f64;
    let mut p = start;
    let mut fine = start;
    for n in 1..=400 {
        p = advance_parcel(&p, h(), g, Fix128::ZERO).expect("step");
        for _ in 0..2 {
            fine = advance_parcel(&fine, h().half(), g, Fix128::ZERO).expect("step");
        }
        let t = n as f64 * hf;
        let want = [x0 + vx * t, y0 + vy * t - G * t * t / 2.0, z0 + vz * t];
        for (a, w) in want.iter().enumerate() {
            let got = p.pos[a].to_f64();
            assert!(
                (got - w).abs() < 1e-12,
                "axis {a} at substep {n}: {got} vs {w}"
            );
            assert!((fine.pos[a].to_f64() - got).abs() < 1e-12);
        }
        assert!((p.vel[1].to_f64() - (vy - G * t)).abs() < 1e-12);
        assert_eq!(p.quanta, 7);
    }
}

/// oracle: the terminal speed. Under `a = g − k|v|v` a falling drop tends to
/// `v_t = √(g/k)` with `k = 3 ρ_a C_d / (4 ρ_w d)`; for a 1 mm drop in air at 20 °C
/// (`ρ_a = 1.204`, `ρ_w = 998.2`, `C_d = 0.47`) `k = 0.42509…` 1/m and `v_t = 4.8030…` m/s.
/// `v_t` is the step's exact fixed point (`(−v_t − g h)/(1 + k v_t h) = −v_t` since
/// `g/v_t = k v_t`), so after the transient the speed is `v_t` to the rounding of the
/// square root (10⁻¹² m/s is well above it and far below the 0.1 % a wrong `k` would move).
/// The same speed comes out at a quarter of the substep.
#[test]
fn a_droplet_falls_at_its_terminal_speed() {
    let cfg = SprayConfig::water_in_air(
        mm(1),
        -Fix128::from_int(1000),
        [Fix128::from_int(-10); 3],
        [Fix128::from_int(10); 3],
    );
    let k_want = 3.0 * 1.204 * 0.47 / (4.0 * 998.2 * 0.001);
    let k = cfg.drag_constant();
    assert!((k.to_f64() - k_want).abs() < 1e-15 * k_want);
    let vt = (G / k_want).sqrt();
    let g = cfg.gravity;
    for div in [1, 4] {
        let hs = h() / Fix128::from_int(div);
        let mut p = Parcel {
            pos: [Fix128::ZERO; 3],
            vel: [Fix128::ZERO; 3],
            quanta: 1,
        };
        // the e-folding time of the approach is v_t / (2 g) ≈ 0.25 s; 20 s is 80 of them
        for _ in 0..(20 * H_DEN * div) {
            p = advance_parcel(&p, hs, g, k).expect("step");
        }
        let v = p.vel[1].to_f64();
        assert!((v + vt).abs() < 1e-12, "div {div}: {v} vs −{vt}");
        assert!(p.vel[0].is_zero() && p.vel[2].is_zero());
    }
}

/// oracle: Rouse's brink depth. For a free overfall from a horizontal channel the depth at
/// the brink is `h_b = 0.715 h_c`, `h_c = (q²/g)^{1/3}` (Rouse 1936, Civil Engineering 6(4));
/// the water leaves at `u_b = q / h_b`, whose Froude number `u_b / √(g h_b)` is then
/// `0.715^{−3/2} = 1.6540…` whatever `q`. Checked against the `f64` closed form over five
/// decades of discharge (relative 10⁻¹², `f64` and `Fix128` both carry far more).
#[test]
fn the_brink_follows_the_rouse_ratio() {
    let g = Fix128::from_ratio(980_665, 100_000);
    let fr_want = 1.0 / (0.715 * 0.715f64.sqrt());
    for e in [1_000_i64, 30_000, 1_000_000, 30_000_000, 100_000_000] {
        let b = brink_state(e, mm(10), h(), g).expect("brink");
        let (q, hc, hb, ub) = brink_f64(e, 1.0 / H_DEN as f64);
        let rel = |got: Fix128, want: f64| (got.to_f64() - want).abs() / want;
        assert!(rel(b.q, q) < 1e-12, "q at e = {e}");
        assert!(rel(b.critical_depth, hc) < 1e-12, "h_c at e = {e}");
        assert!(rel(b.brink_depth, hb) < 1e-12, "h_b at e = {e}");
        assert!(rel(b.speed, ub) < 1e-12, "u_b at e = {e}");
        let fr = b.speed.to_f64() / (G * b.brink_depth.to_f64()).sqrt();
        assert!((fr - fr_want).abs() < 1e-9, "Froude {fr} at e = {e}");
    }
}

/// oracle: the cube root is exact where the root is a [`Fix128`]: `n³ ↦ n` for integers and
/// `(m/2ᵏ)³ ↦ m/2ᵏ` for dyadic fractions (every operand is exact, so Newton's iteration from
/// above stops on the root). Elsewhere it brackets the real root within one ulp: the result
/// `x` has `x³ ≤ a` or `(x − ulp)³ < a ≤ x³`.
#[test]
fn the_cube_root_is_exact_on_cubes() {
    for n in 0..60i64 {
        let x = Fix128::from_int(n);
        assert_eq!(cbrt(x * x * x), Some(x), "{n}³");
    }
    for (m, k) in [(1i64, 1u32), (3, 2), (5, 3), (7, 4), (13, 5)] {
        let x = Fix128::from_ratio(m, 1 << k);
        assert_eq!(cbrt(x * x * x), Some(x), "({m}/2^{k})³");
    }
    let ulp = Fix128::from_raw(0, 1);
    for a in [2i64, 3, 10, 1000, 123_456_789] {
        let a = Fix128::from_int(a);
        let x = cbrt(a).expect("root");
        let below = x - ulp;
        assert!(below * below * below < a && a <= x * x * x || x * x * x <= a);
        let r = cbrt_f64(a.to_f64());
        let rel = (x.to_f64() - r).abs() / r;
        assert!(rel < 1e-15);
    }
    let small = Fix128::from_ratio(1, 1_000_000);
    let x = cbrt(small).expect("root");
    assert!((x.to_f64() - 0.01).abs() < 1e-15);
}

/// The clock of face `f` as the law states it, on its own: it begins at
/// `((5 f) mod 8) / 8` of `T`, runs with the substeps, and at or past `T (1 − 1/1024)` the
/// face lets go and the clock returns to 0. `tick` gives the time gathered at a start.
struct Clock(f64);

impl Clock {
    fn of_face(f: usize) -> Self {
        Self(((5 * f) % 8) as f64 / 8.0 / T_DEN as f64)
    }

    fn tick(&mut self, h: f64) -> Option<f64> {
        self.0 += h;
        (self.0 >= (1.0 - 1.0 / 1024.0) / T_DEN as f64).then(|| core::mem::take(&mut self.0))
    }
}

/// The face number of the one open cell's `+x` edge (its faces are `−x, +x, −z, +z`).
const EAST: usize = 1;

/// oracle: the throw of a nappe. The open cell spills over its `+x` face; its first parcel
/// carries the face's quarter of the film's outflow gathered since the clock last returned
/// to 0, `e` quanta in a time `t`, and leaves the brink at `x₀ = 0.205` m,
/// `y₀ = b + h_b/2`, at `u_b` along `+x` (closed form from `e` and `t`, Rouse); after `n`
/// substeps it sits at `(x₀ + u_b n h, y₀ − g (n h)²/2)` (no drag). It lands at the end of
/// the first substep in which it is at or below the target's surface, which lies between the
/// still water (2 mm) and that plus the whole upper water (5 mm over the same area): so `n`
/// lies between the two crossing counts, and the target cell under `x₀ + u_b n h` rises the
/// most one substep later. Positions are compared to 10⁻⁹ m (`f64` against `Fix128`; one
/// substep of travel is `u_b h ≈ 10⁻³` m).
#[test]
fn a_nappe_lands_at_the_closed_form_throw() {
    let mut w = scene(FilmEdge::Closed, false);
    let dt = h();
    let hf = 1.0 / H_DEN as f64;
    let bed = (UPPER_BED_MM as f64 / 1000.0 / QUANTUM_M).floor() * QUANTUM_M;
    let mut clock = Clock::of_face(EAST);
    let (mut taken, mut out) = (0i64, 0i64);
    // step until the first start that has water: the spray reads the outflow one substep late
    let (e, t, east) = loop {
        w.step(dt).expect("step");
        let v = spray_view(&w.participant_state(2).expect("spray"));
        let go = clock.tick(hf);
        let seen = v.parcels.iter().find(|(_, v, _)| v[0] > 0.0).copied();
        if let Some(t) = go {
            let water = out - taken;
            taken = out;
            if water > 0 {
                assert_eq!(water % 4, 0, "the four faces spill alike");
                break (water / 4, t, seen.expect("a parcel leaving +x"));
            }
        }
        assert!(seen.is_none(), "a parcel before the clock let it go");
        out = film_ledger(&w.participant_state(0).expect("upper")).2;
    };
    assert_eq!(east.2, e, "the parcel carries what its face gathered");
    let (_, _, hb, ub) = brink_f64(e, t);
    let (x0, y0) = (0.205, bed + hb / 2.0);
    let at = |n: f64| (x0 + ub * n * hf, y0 - G * (n * hf) * (n * hf) / 2.0);
    let (x1, y1) = at(1.0);
    assert!((east.0[0] - x1).abs() < 1e-9, "{} vs {x1}", east.0[0]);
    assert!((east.0[1] - y1).abs() < 1e-9, "{} vs {y1}", east.0[1]);
    assert!((east.0[2] - 0.2).abs() < 1e-9);
    assert!((east.1[0] - ub).abs() < 1e-9 && (east.1[1] + G * hf).abs() < 1e-9);
    let cross = |level_m: f64| {
        (1..)
            .find(|n| at(f64::from(*n)).1 <= level_m)
            .expect("lands")
    };
    let lo = cross((TARGET_DEPTH_MM + UPPER_DEPTH_MM) as f64 / 1000.0);
    let hi = cross(TARGET_DEPTH_MM as f64 / 1000.0);
    let mut n = 1u32; // substeps flown since the brink
    loop {
        w.step(dt).expect("step");
        n += 1;
        let v = spray_view(&w.participant_state(2).expect("spray"));
        let still = v
            .parcels
            .iter()
            .any(|(p, vel, q)| *q == e && vel[0] > 0.0 && (p[0] - at(f64::from(n)).0).abs() < 1e-6);
        if still {
            assert!(n <= hi, "flew past the crossing");
            continue;
        }
        assert!(
            (lo..=hi).contains(&n),
            "landed after {n} substeps, closed form {lo}..={hi}"
        );
        let c = (at(f64::from(n)).0 / CELL_M).floor() as usize + 20 * N;
        // the deposit reaches the film one substep later; the still water spreads part of it
        // to the neighbours in that substep, so the landing cell rises the most
        let before = w.participant_state(1).expect("target");
        w.step(dt).expect("step");
        let after = w.participant_state(1).expect("target");
        let depth = |s: &[u8], c: usize| i64_at(s, 112 + c * 20);
        let rise: Vec<i64> = (0..N * N)
            .map(|k| depth(&after, k) - depth(&before, k))
            .collect();
        let top = *rise.iter().max().expect("cells");
        assert!(top > 0, "nothing landed");
        assert_eq!(rise[c], top, "cell {c} is not where the parcel landed");
        break;
    }
}

/// A raised open cell under steady rain with nothing below it but the floor: every quantum
/// of rain leaves over its four faces. Participant 0 is the film, 1 the spray.
struct Tap {
    world: PhysicsWorld,
    bound: u64,
}

/// Rain of the tap (m/s): each face carries `R l / 4 = 2.5·10⁻⁷` m²/s.
const TAP_RAIN: f64 = 1e-4;

fn tap_film(config: impl FnOnce(&mut FilmConfig)) -> WaterFilm {
    let bed = FilmBed::from_heights(1, 1, mm(10), (mm(195), mm(195)), &[mm(990)], 1).expect("bed");
    let mut c = FilmConfig::water(FilmScheme::DiffusionWave, FilmEdge::Open);
    c.rain = Fix128::from_ratio(1, 10_000);
    config(&mut c);
    WaterFilm::new(c, bed)
        .expect("film")
        .with_spray_ports(ports(10))
        .expect("ports")
}

/// The tap's air: the floor at 0, a box 2 m wide and 1 m high.
fn tap_air(drop_mm: i64) -> SprayConfig {
    let one = Fix128::ONE;
    SprayConfig::water_in_air(
        mm(drop_mm),
        Fix128::ZERO,
        [-one, -one, -one],
        [one, one, one],
    )
}

fn tap(film: WaterFilm, air: SprayConfig, launch: usize) -> Tap {
    let mut spray = WaterSpray::new(air, vec![SpraySource::from_film(&film, ports(10))], vec![])
        .expect("spray");
    for _ in 0..launch {
        assert!(spray.launch(Parcel {
            pos: [Fix128::ZERO, mm(900), Fix128::ZERO],
            vel: [Fix128::ZERO; 3],
            quanta: 3,
        }));
    }
    tap_of(film, spray)
}

/// The film and a spray made for it in a world.
fn tap_of(film: WaterFilm, spray: WaterSpray) -> Tap {
    let up = ports(10);
    let bound = spray.parcel_bound().expect("bound");
    let mut world = PhysicsWorld::new(PhysicsConfig {
        gravity: Vec3Fix::new(Fix128::ZERO, g_neg(), Fix128::ZERO),
        substeps: 1,
        ..PhysicsConfig::default()
    });
    let ch = |count| FieldLayout::Channels { count };
    world
        .declare_field(up.emit, ch(4), FieldMode::Replace)
        .expect("emit");
    world
        .declare_field(up.surface, ch(2), FieldMode::Replace)
        .expect("surface");
    world
        .declare_field(up.land, ch(1), FieldMode::Sum)
        .expect("land");
    world.add_participant(Box::new(film)).expect("film");
    world.add_participant(Box::new(spray)).expect("spray");
    Tap { world, bound }
}

impl Tap {
    fn step(&mut self, h: Fix128) -> SprayView {
        self.world.step(h).expect("step");
        spray_view(&self.world.participant_state(1).expect("spray"))
    }

    /// The film's outflow so far (quanta).
    fn outflow(&self) -> i64 {
        film_ledger(&self.world.participant_state(0).expect("film")).2
    }
}

/// `n / (d T_DEN)` s: a substep as a fraction of the interval.
fn of_interval(n: i64, d: i64) -> Fix128 {
    Fix128::from_ratio(n, d * T_DEN)
}

/// The parcels started in the last substep `h`: without drag they alone move down at `g h`.
fn fresh(v: &SprayView, h: Fix128) -> Vec<[f64; 3]> {
    let fall = -G * h.to_f64();
    v.parcels
        .iter()
        .filter(|p| (p.1[1] - fall).abs() < 1e-9)
        .map(|p| p.1)
        .collect()
}

fn dragless(mut air: SprayConfig) -> SprayConfig {
    air.drag_coefficient = Fix128::ZERO;
    air
}

/// oracle: a face starts one parcel an interval, whatever the substep. Under steady rain
/// the tap's four faces start `4 · 2 s / T` parcels in 2 s at a quarter and at a sixteenth
/// of the interval, to within one a face, and what they carry is the rain of 2 s to within
/// the water of one interval at each end. (A parcel a substep would give 4 and 16 times as
/// many.)
#[test]
fn the_number_of_parcels_does_not_follow_the_substep() {
    assert_eq!(release_interval(), Fix128::from_ratio(1, T_DEN));
    let interval_water = TAP_RAIN / QUANTUM_M / T_DEN as f64;
    for parts in [4, 16] {
        let mut t = tap(tap_film(|_| {}), dragless(tap_air(2)), 0);
        let h = of_interval(1, parts);
        for _ in 0..5 * T_DEN * parts {
            t.step(h);
        }
        let before = t.step(h).emitted;
        let (mut starts, mut last) = (0i64, before);
        for _ in 0..2 * T_DEN * parts {
            let v = t.step(h);
            starts += fresh(&v, h).len() as i64;
            last = v.emitted;
        }
        let want = 4 * 2 * T_DEN;
        assert!((starts - want).abs() <= 4, "{starts} starts, {want} wanted");
        let (got, rain) = ((last - before) as f64, 2.0 * TAP_RAIN / QUANTUM_M);
        assert!(
            (got - rain).abs() <= 2.0 * interval_water,
            "{got} quanta in 2 s, rain {rain}"
        );
    }
}

/// Eight substeps of an eighth of the interval make one interval: every face starts at every
/// eighth substep, not at the ninth (1/480 cut to `2⁻⁶⁴`, eight times, is less than 1/60 cut to
/// `2⁻⁶⁴`; four times 1/240 is not, so quarters would not show it).
#[test]
fn a_face_starts_a_parcel_every_eighth_part_of_eight() {
    let mut t = tap(tap_film(|_| {}), dragless(tap_air(2)), 0);
    let h = of_interval(1, 8);
    for _ in 0..T_DEN * 8 {
        t.step(h);
    }
    let (mut last, mut gaps) = (None, 0);
    for n in 0..200 {
        let v = t.step(h);
        if fresh(&v, h).iter().any(|v| v[0] > 0.0) {
            if let Some(l) = last {
                assert_eq!(n - l, 8, "at substep {n}");
                gaps += 1;
            }
            last = Some(n);
        }
    }
    assert!(gaps >= 20, "{gaps} gaps compared");
}

/// The four faces of the tap begin at 0, 5/8, 2/8 and 7/8 of the interval, so at an eighth
/// of the interval no two of them start in the same substep.
#[test]
fn neighbouring_faces_start_apart() {
    let mut t = tap(tap_film(|_| {}), dragless(tap_air(2)), 0);
    let h = of_interval(1, 8);
    for _ in 0..T_DEN * 8 {
        t.step(h);
    }
    let mut starts = 0;
    for n in 0..80 {
        let v = t.step(h);
        let k = fresh(&v, h).len();
        assert!(k <= 1, "{k} faces start at substep {n}");
        starts += k;
    }
    assert_eq!(starts, 40, "four faces in ten intervals");
}

/// oracle: the steady throw from the rain alone. Each face carries `q = R l² / (4 l)`, so a
/// parcel leaves at the closed-form `u_b(q)` from `bed + h_b/2`, and `n` substeps later
/// (counted from its fall speed `g n h`) sits at `(x₀ + u_b n h, y₀ − g (n h)²/2)`. A
/// parcel carries about 1,800 quanta (`T = 1/60` s), and the film's whole-quantum transfers
/// move that by a few, which the cube root brings below 1 % of the speed. Reckoning the
/// discharge over the substep instead of the time gathered gives 1.6 and 2.5 times the speed
/// at a quarter and a sixteenth of the interval.
#[test]
fn a_steady_nappe_flies_the_closed_form_at_two_substeps() {
    let (_, _, hb, ub) = brink_of(TAP_RAIN * CELL_M / 4.0);
    for parts in [4, 16] {
        let mut t = tap(tap_film(|_| {}), dragless(tap_air(2)), 0);
        let h = of_interval(1, parts);
        let mut v = t.step(h);
        for _ in 0..5 * T_DEN * parts {
            v = t.step(h);
        }
        let mut compared = 0;
        for (p, vel, _) in v.parcels.iter().filter(|(_, vel, _)| vel[0] > 0.0) {
            let time = -vel[1] / G;
            let (x, y) = (0.205 + ub * time, 0.99 + hb / 2.0 - G * time * time / 2.0);
            assert!((vel[0] / ub - 1.0).abs() < 0.01, "{} vs {ub}", vel[0]);
            assert!(
                (p[0] - x).abs() < 0.01 * ub * time + 1e-9,
                "{} vs {x}",
                p[0]
            );
            assert!((p[1] - y).abs() < 0.01 * hb + 1e-6, "{} vs {y}", p[1]);
            compared += 1;
        }
        assert!(compared >= 10, "{compared} parcels compared");
    }
}

/// An edge that runs dry still sends the water it gathered: after the film's last outflow
/// the faces hold none within `T + h` (and the substep the spray reads late).
#[test]
fn a_dried_edge_sends_its_last_water() {
    let mut film = tap_film(|c| {
        c.rain = Fix128::ZERO;
        c.evaporation = Fix128::from_ratio(1, 1000);
        c.wet_threshold = 0;
    });
    assert!(film.set_initial_depth(0, 0, metres_to_quanta(mm(1))));
    let mut t = tap(film, tap_air(2), 0);
    let h = of_interval(1, 8);
    let (mut out, mut last_out, mut last_waiting) = (0, 0, 0);
    for n in 1..=4 * T_DEN * 8 {
        let v = t.step(h);
        if v.gathered() > 0 {
            last_waiting = n;
        }
        let o = t.outflow();
        if o > out {
            (out, last_out) = (o, n);
        }
    }
    assert!(out > 0 && last_out < 3 * T_DEN * 8, "the edge ran dry");
    assert!(last_waiting > 0, "a face gathered water");
    assert!(
        last_waiting <= last_out + 1 + 8 + 1,
        "water waited until {last_waiting}, the last outflow was at {last_out}"
    );
}

/// oracle: water as integers at every substep length, whether it divides the interval or
/// not, or is longer: at every substep `emitted + gathered` is the film's outflow of the
/// substep before, and the emitted water is in the air, on the floor or out of the box.
#[test]
fn water_is_exact_at_every_substep_length() {
    for (a, b) in [(1, 4), (3, 10), (7, 10), (1, 1), (17, 10), (3, 1)] {
        let mut t = tap(tap_film(|_| {}), tap_air(2), 0);
        let h = of_interval(a, b);
        let mut prev = 0;
        let mut waited = 0;
        for n in 0..400 {
            let v = t.step(h);
            assert_eq!(v.emitted + v.gathered(), prev, "h = {a}/{b} T, substep {n}");
            let air: i64 = v.parcels.iter().map(|p| p.2).sum();
            assert_eq!(v.emitted, air + v.landed + v.floor + v.escaped);
            waited += usize::from(v.gathered() > 0);
            prev = t.outflow();
        }
        assert!(prev > 0);
        assert_eq!(
            waited > 0,
            a < b,
            "h = {a}/{b} T: {waited} substeps with water waiting"
        );
    }
}

/// A world saved while its faces hold water between two starts and stepped again ends on the
/// bytes of the world that ran through.
#[test]
fn a_rewind_inside_an_interval_is_bit_identical() {
    let h = of_interval(3, 10);
    let make = || tap(tap_film(|_| {}), tap_air(2), 0);
    let mut through = make();
    let mut back = make();
    // the tap stands empty for the first half second
    for n in 0.. {
        let v = back.step(h);
        through.step(h);
        if n >= 600 && v.gathered() > 0 && v.faces.iter().any(|f| f.0 > 0.0) {
            break;
        }
        assert!(n < 610, "no water waited between two starts");
    }
    let snap = back.world.snapshot_world();
    for _ in 0..7 {
        back.step(h);
    }
    back.world.restore_world(&snap).expect("restore");
    for _ in 0..90 {
        back.step(h);
        through.step(h);
    }
    assert_eq!(back.world.snapshot_world(), through.world.snapshot_world());
}

/// The parcels in the air never pass the bound, at substeps of an eighth of the interval up
/// to 1 s and with the substep changing every step; at the short ones they come to at least
/// 60 % of it (the bound reckons with a brink at 7.15 m/s, the tap's is below 0.1 m/s). At a
/// substep longer than the fall every parcel lands within the substep it starts in.
#[test]
fn the_parcels_stay_within_the_bound() {
    let s = Fix128::from_ratio;
    let fixed = [
        (of_interval(1, 8), true),
        (of_interval(1, 4), true),
        (of_interval(7, 10), false),
        (of_interval(2, 1), false),
        (s(1, 20), false),
        (s(33, 100), false),
        (s(1, 1), false),
    ];
    for drop in [1, 5] {
        for (h, close) in fixed {
            let mut t = tap(tap_film(|_| {}), tap_air(drop), 0);
            let steps = (3.0 / h.to_f64()) as usize + 5;
            let (mut most, mut emitted) = (0, 0);
            for _ in 0..steps {
                let v = t.step(h);
                most = most.max(v.parcels.len() as u64);
                emitted = v.emitted;
            }
            assert!(emitted > 0, "no parcel started");
            assert!(most <= t.bound, "{most} parcels, bound {}", t.bound);
            assert!(!close || most * 10 >= t.bound * 6, "{most} of {}", t.bound);
        }
        let mut t = tap(tap_film(|_| {}), tap_air(drop), 0);
        for n in 0..1200 {
            let h = of_interval([1, 9, 3, 14, 6][n % 5], 10);
            let k = t.step(h).parcels.len() as u64;
            assert!(k <= t.bound, "{k} parcels, bound {}", t.bound);
        }
    }
}

/// The bound against counts worked out apart from the crate (the flight time of
/// `w' = g − k (u + w)(w + g T)`, `u = 7.15` m/s, over 1 m, in `f64`): 0.649 s, 0.538 s and
/// 0.483 s for 1, 2 and 5 mm are 40, 34 and 31 parcels a face.
#[test]
fn the_bound_has_the_counted_values() {
    for (drop, a_face) in [(1, 40), (2, 34), (5, 31)] {
        assert_eq!(tap(tap_film(|_| {}), tap_air(drop), 0).bound, 4 * a_face);
    }
}

/// oracle: without drag the bound's fall takes `n` steps of `d = 1/8192` s for a height of at
/// most `g d² n (n − 1) / 2`: 313.80 m at its limit of 65,536 steps. A box of 313.7 m has a
/// bound, one of 313.9 m is refused; the spray itself is built and runs in both.
#[test]
fn a_box_too_tall_for_the_bound_is_refused() {
    let limit = G / (8192.0 * 8192.0) * 65_536.0 * 65_535.0 / 2.0;
    assert!(313.7 < limit && limit < 313.9, "{limit}");
    for (tenths, taken) in [(3137, true), (3139, false)] {
        let film = tap_film(|_| {});
        let mut air = dragless(tap_air(2));
        air.bounds_max[1] = Fix128::from_ratio(tenths, 10);
        let spray = WaterSpray::new(air, vec![SpraySource::from_film(&film, ports(10))], vec![])
            .expect("the spray is built in any box");
        match spray.parcel_bound() {
            Ok(n) => assert!(taken && n > 0),
            Err(e) => assert!(!taken && e == SprayBoundError::BoxTooTall),
        }
    }
}

/// More parcels than the bound (here thrown in by hand) cost time and nothing else: the
/// ledger stays exact while they are in the air and after they have landed.
#[test]
fn water_stays_exact_past_the_bound() {
    let extra = 400;
    let mut t = tap(tap_film(|_| {}), tap_air(2), extra);
    assert!((extra as u64) > t.bound);
    let h = of_interval(1, 2);
    let mut prev = 0;
    let mut most = 0;
    for _ in 0..2 * 2 * T_DEN {
        let v = t.step(h);
        let air: i64 = v.parcels.iter().map(|p| p.2).sum();
        assert_eq!(v.emitted + v.gathered(), prev + 3 * extra as i64);
        assert_eq!(v.emitted, air + v.landed + v.floor + v.escaped);
        most = most.max(v.parcels.len() as u64);
        prev = t.outflow();
    }
    assert!(most > t.bound, "{most} parcels, bound {}", t.bound);
}

/// oracle: conservation as integers across the coupling. The film books every quantum that
/// leaves an open edge as outflow, the spray holds it as gathered or emitted exactly one
/// substep later (it reads the committed emit field), and every quantum the spray lands is a deposit on the
/// target film exactly one substep later. So at every step
/// `emitted(t) + gathered(t) = outflow(t − 1)`, `deposits(t) = landed(t − 1)`, each film holds
/// `initial + deposits − outflow`, and `emitted = airborne + landed + floor + escaped`. The
/// open target spills too, so its edge water flies to the floor or out of the box.
#[test]
fn water_is_conserved_to_the_last_quantum_across_film_and_spray() {
    let mut w = scene(FilmEdge::Open, false);
    let dt = h();
    let mut prev_out = 0i64;
    let mut prev_landed = 0i64;
    let mut floor_seen = false;
    for _ in 0..600 {
        w.step(dt).expect("step");
        let (i0, d0, o0, held0) = film_ledger(&w.participant_state(0).expect("upper"));
        let (i1, d1, o1, held1) = film_ledger(&w.participant_state(1).expect("target"));
        let v = spray_view(&w.participant_state(2).expect("spray"));
        assert_eq!(held0, i0 + d0 - o0, "upper film ledger");
        assert_eq!(held1, i1 + d1 - o1, "target film ledger");
        assert_eq!(d0, 0, "nothing lands on the upper film");
        assert_eq!(
            v.emitted + v.gathered(),
            prev_out,
            "gathered or emitted one substep after the outflow"
        );
        assert_eq!(d1, prev_landed, "deposited one substep after the landing");
        let airborne: i64 = v.parcels.iter().map(|p| p.2).sum();
        assert_eq!(v.emitted, airborne + v.landed + v.floor + v.escaped);
        prev_out = o0 + o1;
        prev_landed = v.landed;
        floor_seen |= v.floor + v.escaped > 0;
    }
    assert!(prev_landed > 0, "the nappe landed");
    assert!(floor_seen, "the open target spilled past every film");
}

/// oracle: a parcel launched away from every film falls to the floor, one launched fast
/// enough leaves the box: the ledger books each parcel's whole quanta there and nothing
/// else. A parcel at `x = −0.5` m (off the target) dropped from rest crosses `y = −1` m
/// after `√(2/g) = 0.4516` s (109 substeps of 1/240 s); a parcel moving at 50 m/s along `z`
/// leaves `z = 1.4` m within 30 substeps, before it falls to the floor.
#[test]
fn a_parcel_past_every_film_goes_to_the_floor() {
    let mut spray = WaterSpray::new(
        still_air(),
        vec![SpraySource::from_film(&upper_film(), ports(10))],
        vec![SprayTarget::from_film(
            &target_film(FilmEdge::Closed),
            ports(20),
        )],
    )
    .expect("spray");
    assert!(spray.launch(Parcel {
        pos: [-mm(500), Fix128::ZERO, mm(200)],
        vel: [Fix128::ZERO; 3],
        quanta: 11,
    }));
    assert!(spray.launch(Parcel {
        pos: [mm(200), mm(500), mm(200)],
        vel: [Fix128::ZERO, Fix128::ZERO, Fix128::from_int(50)],
        quanta: 13,
    }));
    let mut w = PhysicsWorld::new(PhysicsConfig {
        gravity: Vec3Fix::new(Fix128::ZERO, g_neg(), Fix128::ZERO),
        substeps: 1,
        ..PhysicsConfig::default()
    });
    let up = ports(10);
    let tp = ports(20);
    let ch = |count| FieldLayout::Channels { count };
    w.declare_field(up.emit, ch(4), FieldMode::Replace)
        .expect("emit");
    w.declare_field(up.surface, ch(2), FieldMode::Replace)
        .expect("s");
    w.declare_field(up.land, ch(1), FieldMode::Sum).expect("l");
    w.declare_field(tp.surface, ch(2 * N * N), FieldMode::Replace)
        .expect("s");
    w.declare_field(tp.land, ch(N * N), FieldMode::Sum)
        .expect("l");
    // a dry upper film emits nothing, so only the launched parcels fly
    let mut dry = upper_film();
    assert!(dry.set_initial_depth(0, 0, 0));
    w.add_participant(Box::new(dry)).expect("upper");
    w.add_participant(Box::new(target_film(FilmEdge::Closed)))
        .expect("target");
    w.add_participant(Box::new(spray)).expect("spray");
    let mut floor_at = None;
    let mut escaped_at = None;
    for n in 1..=200u32 {
        w.step(h()).expect("step");
        let v = spray_view(&w.participant_state(2).expect("spray"));
        if v.floor > 0 && floor_at.is_none() {
            floor_at = Some(n);
            assert_eq!(v.floor, 11);
        }
        if v.escaped > 0 && escaped_at.is_none() {
            escaped_at = Some(n);
            assert_eq!(v.escaped, 13);
        }
        assert_eq!(v.landed, 0);
        assert_eq!(v.emitted, 24);
    }
    let t_floor = (2.0 / G).sqrt() * H_DEN as f64;
    let fa = f64::from(floor_at.expect("floor"));
    assert!(
        fa >= t_floor && fa < t_floor + 1.0,
        "floor at {fa}, closed form {t_floor}"
    );
    let t_out = (1.4 - 0.2) / 50.0 * H_DEN as f64;
    let ea = f64::from(escaped_at.expect("escaped"));
    assert!(
        ea >= t_out && ea < t_out + 1.0,
        "escaped at {ea}, closed form {t_out}"
    );
}

/// oracle: a parcel lands on a film only from above. A closed `N × N` shelf 0.3 m up holds
/// 2 mm of water over the box's middle (0 to 0.4 m in `x` and `z`). Three parcels:
/// (a) one flying under it at `y = 0.1` m, 5 m/s along `z` from `z = 0.02` m, spends about 18
/// substeps under the shelf, below its surface but below its bed when each substep began, so
/// it passes and leaves the box at `z = 1.4` m (`(1.4 − 0.02) / 5 · 240 = 66.2` substeps,
/// having fallen 0.37 m, above the floor); the surface-only rule books it on the shelf;
/// (b) one dropped from rest at `y = 0.5` m crosses the shelf's surface (0.302 m) after
/// `√(2 · 0.198 / g) · 240 = 48.2` substeps and lands;
/// (c) one launched inside the shelf's water layer (`y = 0.301` m, between the bed and the
/// surface) lands at the second substep, the first that reads the shelf's committed surface;
/// a rule that needs the parcel to start above the surface never lands it and it would fall
/// to the floor. The shelf then holds its water and the 7 + 5 landed quanta, no more.
#[test]
fn a_parcel_under_a_raised_film_passes_it() {
    let heights = vec![mm(300); N * N];
    let bed = FilmBed::from_heights(N, N, mm(10), (Fix128::ZERO, Fix128::ZERO), &heights, 1)
        .expect("bed");
    let mut shelf = WaterFilm::new(
        FilmConfig::water(FilmScheme::DiffusionWave, FilmEdge::Closed),
        bed,
    )
    .expect("film");
    let d = metres_to_quanta(mm(TARGET_DEPTH_MM));
    for k in 0..N {
        for i in 0..N {
            assert!(shelf.set_initial_depth(i, k, d));
        }
    }
    let shelf = shelf.with_spray_ports(ports(20)).expect("ports");
    let mut spray = WaterSpray::new(
        still_air(),
        vec![SpraySource::from_film(&upper_film(), ports(10))],
        vec![SprayTarget::from_film(&shelf, ports(20))],
    )
    .expect("spray");
    assert!(spray.launch(Parcel {
        pos: [mm(100), mm(100), mm(20)],
        vel: [Fix128::ZERO, Fix128::ZERO, Fix128::from_int(5)],
        quanta: 11,
    }));
    assert!(spray.launch(Parcel {
        pos: [mm(305), mm(301), mm(155)],
        vel: [Fix128::ZERO; 3],
        quanta: 5,
    }));
    assert!(spray.launch(Parcel {
        pos: [mm(205), mm(500), mm(255)],
        vel: [Fix128::ZERO; 3],
        quanta: 7,
    }));
    let mut w = PhysicsWorld::new(PhysicsConfig {
        gravity: Vec3Fix::new(Fix128::ZERO, g_neg(), Fix128::ZERO),
        substeps: 1,
        ..PhysicsConfig::default()
    });
    let up = ports(10);
    let tp = ports(20);
    let ch = |count| FieldLayout::Channels { count };
    w.declare_field(up.emit, ch(4), FieldMode::Replace)
        .expect("emit");
    w.declare_field(up.surface, ch(2), FieldMode::Replace)
        .expect("s");
    w.declare_field(up.land, ch(1), FieldMode::Sum).expect("l");
    w.declare_field(tp.surface, ch(2 * N * N), FieldMode::Replace)
        .expect("s");
    w.declare_field(tp.land, ch(N * N), FieldMode::Sum)
        .expect("l");
    let mut dry = upper_film();
    assert!(dry.set_initial_depth(0, 0, 0));
    w.add_participant(Box::new(dry)).expect("upper");
    w.add_participant(Box::new(shelf)).expect("shelf");
    w.add_participant(Box::new(spray)).expect("spray");
    let mut escaped_at = None;
    let mut landed_at = None;
    for n in 1..=80u32 {
        w.step(h()).expect("step");
        let v = spray_view(&w.participant_state(2).expect("spray"));
        if v.escaped > 0 && escaped_at.is_none() {
            escaped_at = Some(n);
            assert_eq!(v.escaped, 11);
        }
        if n == 2 {
            assert_eq!(
                v.landed, 5,
                "the parcel inside the water layer lands at once"
            );
        }
        if v.landed > 5 && landed_at.is_none() {
            landed_at = Some(n);
            assert_eq!(v.landed, 12, "the parcel under the shelf does not land");
        }
        assert_eq!(v.floor, 0);
    }
    let t_out = (1.4 - 0.02) / 5.0 * H_DEN as f64;
    let ea = f64::from(escaped_at.expect("the parcel under the shelf leaves the box"));
    assert!(
        ea >= t_out && ea < t_out + 1.0,
        "escaped at {ea}, closed form {t_out}"
    );
    let t_land = (2.0 * (0.5 - 0.302) / G).sqrt() * H_DEN as f64;
    let la = f64::from(landed_at.expect("the dropped parcel lands"));
    assert!(
        la >= t_land && la < t_land + 1.0,
        "landed at {la}, closed form {t_land}"
    );
    // the shelf holds its water and the 7 + 5 landed quanta, none from the parcel under it
    let state = w.participant_state(1).expect("shelf");
    let held: i64 = (0..N * N).map(|c| i64_at(&state, 112 + c * 20)).sum();
    assert_eq!(held, d * (N * N) as i64 + 12);
}

/// The spray (and both films) are carried by the world's snapshot: a world rewound to step
/// 40, with parcels in the air, and stepped again ends with the same snapshot as the world
/// that ran straight through.
#[test]
fn rewind_and_rerun_are_bit_identical() {
    let dt = h();
    let mut straight = scene(FilmEdge::Open, false);
    for _ in 0..120 {
        straight.step(dt).expect("step");
    }
    let mut rewound = scene(FilmEdge::Open, false);
    for _ in 0..40 {
        rewound.step(dt).expect("step");
    }
    assert!(!spray_view(&rewound.participant_state(2).expect("spray"))
        .parcels
        .is_empty());
    let snap = rewound.snapshot_world();
    for _ in 0..17 {
        rewound.step(dt).expect("step");
    }
    rewound.restore_world(&snap).expect("restore");
    for _ in 0..80 {
        rewound.step(dt).expect("step");
    }
    assert_eq!(rewound.snapshot_world(), straight.snapshot_world());
}

/// Every parcel moves on its own and the landings are summed per cell, so visiting the
/// parcels backwards leaves the world bit for bit the same.
#[test]
fn parcel_order_does_not_change_the_state() {
    let dt = h();
    let mut fwd = scene(FilmEdge::Open, false);
    let mut back = scene(FilmEdge::Open, true);
    for _ in 0..150 {
        fwd.step(dt).expect("step");
        back.step(dt).expect("step");
    }
    assert!(spray_view(&fwd.participant_state(2).expect("spray")).landed > 0);
    assert_eq!(fwd.snapshot_world(), back.snapshot_world());
}

/// A payload of another length, version or configuration, with a parcel without water, a
/// face clock outside `0 ≤ c < T (1 − 1/1024)`, gathered water below 0 or a
/// ledger whose airborne water is not the parcels' sum is refused; the genuine one passes.
#[test]
fn a_tampered_payload_is_refused() {
    let make = || {
        WaterSpray::new(
            still_air(),
            vec![SpraySource::from_film(&upper_film(), ports(10))],
            vec![SprayTarget::from_film(
                &target_film(FilmEdge::Closed),
                ports(20),
            )],
        )
        .expect("spray")
    };
    let mut s = make();
    for q in [5, 9] {
        assert!(s.launch(Parcel {
            pos: [mm(100), mm(100), mm(100)],
            vel: [Fix128::ZERO; 3],
            quanta: q,
        }));
    }
    let mut good = Vec::new();
    s.write_state(&mut good);
    assert_eq!(good.len(), s.payload_len());
    assert_eq!(s.check_state(&good), Ok(()));
    let mut fresh = make();
    fresh.read_state(&good);
    assert_eq!(fresh.parcels(), s.parcels());
    assert_eq!(fresh.ledger(), s.ledger());

    let mut short = good.clone();
    short.pop();
    assert!(matches!(
        s.check_state(&short),
        Err(StateError::Length { .. })
    ));
    for bit in 0..32 {
        let mut version = good.clone();
        version[bit / 8] ^= 1 << (bit % 8);
        assert_eq!(s.check_state(&version), Err(StateError::InvalidValue));
    }
    // version 1 had the header and the parcels, and no block per face
    let mut old = good[..56 + 2 * 104].to_vec();
    old[..4].copy_from_slice(&1u32.to_le_bytes());
    assert_eq!(s.check_state(&old), Err(StateError::InvalidValue));
    let mut after = Vec::new();
    s.write_state(&mut after);
    assert_eq!(after, good);
    let mut digest = good.clone();
    digest[4] ^= 1;
    assert_eq!(s.check_state(&digest), Err(StateError::InvalidValue));
    let mut empty_parcel = good.clone();
    empty_parcel[56 + 96..56 + 104].copy_from_slice(&0i64.to_le_bytes());
    assert_eq!(s.check_state(&empty_parcel), Err(StateError::InvalidValue));
    let mut ledger = good.clone();
    ledger[20..28].copy_from_slice(&15i64.to_le_bytes());
    assert_eq!(s.check_state(&ledger), Err(StateError::InvalidValue));
    let mut count = good.clone();
    count[52..56].copy_from_slice(&3u32.to_le_bytes());
    assert!(matches!(
        s.check_state(&count),
        Err(StateError::Length { .. })
    ));
    // the face blocks follow the two parcels: clock (hi, lo), gathered quanta
    let face = 56 + 2 * 104 + 24;
    let put = |clock: Fix128, water: i64| {
        let mut b = good.clone();
        b[face..face + 8].copy_from_slice(&clock.hi.to_le_bytes());
        b[face + 8..face + 16].copy_from_slice(&clock.lo.to_le_bytes());
        b[face + 16..face + 24].copy_from_slice(&water.to_le_bytes());
        s.check_state(&b)
    };
    let ulp = Fix128::from_raw(0, 1);
    let due = release_interval() - release_interval() / Fix128::from_int(1024);
    assert_eq!(put(Fix128::ZERO, 0), Ok(()));
    assert_eq!(put(due - ulp, 7), Ok(()));
    for (clock, water) in [(due, 7), (-ulp, 7), (Fix128::ZERO, -1)] {
        assert_eq!(put(clock, water), Err(StateError::InvalidValue));
    }
    // emitted (14 quanta) and what all faces hold have to fit 64 bits together
    assert_eq!(put(Fix128::ZERO, i64::MAX - 14), Ok(()));
    assert_eq!(
        put(Fix128::ZERO, i64::MAX - 13),
        Err(StateError::InvalidValue)
    );
    let mut two = good.clone();
    for f in [0, 1] {
        let at = 56 + 2 * 104 + f * 24 + 16;
        two[at..at + 8].copy_from_slice(&i64::MAX.to_le_bytes());
    }
    assert_eq!(s.check_state(&two), Err(StateError::InvalidValue));
    // counts whose sum wraps round to the right airborne water
    let mut wrapped = good.clone();
    for (at, v) in [(28, i64::MAX), (36, i64::MAX), (44, 2)] {
        wrapped[at..at + 8].copy_from_slice(&v.to_le_bytes());
    }
    assert_eq!(s.check_state(&wrapped), Err(StateError::InvalidValue));
    // a spray of another configuration refuses this one's payload
    let mut other_cfg = still_air();
    other_cfg.floor_y = -Fix128::from_int(2);
    let other = WaterSpray::new(
        other_cfg,
        vec![SpraySource::from_film(&upper_film(), ports(10))],
        vec![],
    )
    .expect("spray");
    assert_eq!(other.check_state(&good), Err(StateError::InvalidValue));
}

/// The water a spray has taken in, emitted and gathered, fits 64 bits or the step stops with
/// `OutOfRange` and no byte of its state changes: a tap's spray that begins 5 quanta below the
/// largest count is refused in the substep the faces give it more, whether that water would
/// still gather (a quarter interval) or start at once (a whole one).
#[test]
fn water_past_64_bits_stops_the_step() {
    let film = || tap_film(|_| {});
    let full = |room: i64| {
        let source = SpraySource::from_film(&film(), ports(10));
        let mut spray = WaterSpray::new(tap_air(2), vec![source], vec![]).expect("spray");
        let mut state = Vec::new();
        spray.write_state(&mut state);
        for at in [20, 28] {
            state[at..at + 8].copy_from_slice(&(i64::MAX - room).to_le_bytes());
        }
        assert_eq!(spray.check_state(&state), Ok(()));
        spray.read_state(&state);
        spray
    };
    let drop = |quanta| Parcel {
        pos: [Fix128::ZERO, mm(900), Fix128::ZERO],
        vel: [Fix128::ZERO; 3],
        quanta,
    };
    assert!(!full(5).launch(drop(6)) && full(5).launch(drop(5)));
    for part in [4, 1] {
        let h = of_interval(1, part);
        let mut t = tap_of(film(), full(5));
        let mut stopped = false;
        for n in 0..1000 {
            let before = t.world.participant_state(1).expect("spray");
            let outflow = t.outflow();
            match t.world.step(h) {
                Ok(()) => assert!(outflow <= 5, "substep {n} took {outflow} quanta"),
                Err(e) => {
                    let text = format!("{e:?}");
                    assert!(text.contains("OutOfRange"), "{text}");
                    assert!(outflow > 5, "substep {n} refused {outflow} quanta");
                    assert_eq!(t.world.participant_state(1).expect("spray"), before);
                    stopped = true;
                    break;
                }
            }
        }
        assert!(stopped, "never refused");
    }
}

/// Each degenerate input has one answer: a configuration with non-positive gravity, negative
/// drag, a drop of no size with drag on or an empty box is [`SprayBuildError::BadConfig`];
/// no source with an open edge is `NoSource`; films of different cell sizes are
/// `CellMismatch`; the brink of no water, no substep, no cell or no gravity is `None`; the
/// cube root of a negative number is `None`; a parcel without water is not launched; a film
/// coupled through repeated port ids is refused.
#[test]
fn degenerate_inputs_are_refused() {
    let src = || vec![SpraySource::from_film(&upper_film(), ports(10))];
    let mut bad = still_air();
    bad.gravity = Fix128::ZERO;
    assert_eq!(
        WaterSpray::new(bad, src(), vec![]).err(),
        Some(SprayBuildError::BadConfig)
    );
    let mut bad = still_air();
    bad.drag_coefficient = -Fix128::ONE;
    assert_eq!(
        WaterSpray::new(bad, src(), vec![]).err(),
        Some(SprayBuildError::BadConfig)
    );
    let mut bad = still_air();
    bad.drag_coefficient = Fix128::from_ratio(47, 100);
    bad.droplet_diameter = Fix128::ZERO;
    assert_eq!(
        WaterSpray::new(bad, src(), vec![]).err(),
        Some(SprayBuildError::BadConfig)
    );
    let mut bad = still_air();
    bad.bounds_max[1] = bad.bounds_min[1];
    assert_eq!(
        WaterSpray::new(bad, src(), vec![]).err(),
        Some(SprayBuildError::BadConfig)
    );
    let closed = target_film(FilmEdge::Closed);
    assert!(closed.edge_faces().is_empty());
    assert_eq!(
        WaterSpray::new(
            still_air(),
            vec![SpraySource::from_film(&closed, ports(20))],
            vec![]
        )
        .err(),
        Some(SprayBuildError::NoSource)
    );
    assert_eq!(
        WaterSpray::new(still_air(), vec![], vec![]).err(),
        Some(SprayBuildError::NoSource)
    );
    let coarse_bed = FilmBed::from_heights(
        2,
        2,
        mm(20),
        (Fix128::ZERO, Fix128::ZERO),
        &[Fix128::ZERO; 4],
        1,
    )
    .expect("bed");
    let coarse = WaterFilm::new(
        FilmConfig::water(FilmScheme::DiffusionWave, FilmEdge::Closed),
        coarse_bed,
    )
    .expect("film");
    assert_eq!(
        WaterSpray::new(
            still_air(),
            src(),
            vec![SprayTarget::from_film(&coarse, ports(30))]
        )
        .err(),
        Some(SprayBuildError::CellMismatch)
    );
    let g = Fix128::from_ratio(980_665, 100_000);
    assert!(brink_state(0, mm(10), h(), g).is_none());
    assert!(brink_state(-5, mm(10), h(), g).is_none());
    assert!(brink_state(5, mm(10), Fix128::ZERO, g).is_none());
    assert!(brink_state(5, Fix128::ZERO, h(), g).is_none());
    assert!(brink_state(5, mm(10), h(), Fix128::ZERO).is_none());
    assert_eq!(cbrt(-Fix128::ONE), None);
    assert_eq!(cbrt(Fix128::ZERO), Some(Fix128::ZERO));
    let mut s = WaterSpray::new(still_air(), src(), vec![]).expect("spray");
    assert!(!s.launch(Parcel {
        pos: [Fix128::ZERO; 3],
        vel: [Fix128::ZERO; 3],
        quanta: 0,
    }));
    assert_eq!(s.ledger().emitted, 0);
    let film = || {
        WaterFilm::new(
            FilmConfig::water(FilmScheme::DiffusionWave, FilmEdge::Open),
            FilmBed::from_heights(
                1,
                1,
                mm(10),
                (Fix128::ZERO, Fix128::ZERO),
                &[Fix128::ZERO],
                1,
            )
            .expect("bed"),
        )
        .expect("film")
    };
    let mut dup = ports(40);
    dup.land = dup.emit;
    assert_eq!(
        film().with_spray_ports(dup).err(),
        Some(FilmBuildError::BadConfig)
    );
    let mut dup = ports(40);
    dup.surface = dup.land;
    assert_eq!(
        film().with_spray_ports(dup).err(),
        Some(FilmBuildError::BadConfig)
    );
}

/// oracle: a parcel is over cell `⌊x / l⌋`, so one `2³²` cells past a target's cell is not over
/// the target on any target machine, also where a `usize` has 32 bits. Four parcels fall from
/// rest at `y = 0.5` m in a box `2³¹` m wide: one over cell `(5, 5)`, and that one moved `2³²`
/// cells along x, back along x, and along z. The first lands (its 7 quanta are the film's only
/// deposit), the others pass the film's height and reach the floor 1 m below it after
/// `√(2 · 1.5 / g) · 240 = 132.7` substeps with their 11 + 13 + 17 quanta.
#[test]
fn a_parcel_four_billion_cells_away_does_not_land() {
    let wide = Fix128::from_int(1 << 31);
    let mut air = still_air();
    for a in [0, 2] {
        air.bounds_min[a] = -wide;
        air.bounds_max[a] = wide;
    }
    let target = target_film(FilmEdge::Closed);
    let mut spray = WaterSpray::new(
        air,
        vec![SpraySource::from_film(&upper_film(), ports(10))],
        vec![SprayTarget::from_film(&target, ports(20))],
    )
    .expect("spray");
    let at = |i: i64| mm(10) * Fix128::from_int(i) + mm(5);
    let far = 1i64 << 32;
    for (i, k, quanta) in [
        (5, 5, 7),
        (5 + far, 5, 11),
        (5 - far, 5, 13),
        (5, 5 + far, 17),
    ] {
        assert!(spray.launch(Parcel {
            pos: [at(i), mm(500), at(k)],
            vel: [Fix128::ZERO; 3],
            quanta,
        }));
    }
    let mut w = PhysicsWorld::new(PhysicsConfig {
        gravity: Vec3Fix::new(Fix128::ZERO, g_neg(), Fix128::ZERO),
        substeps: 1,
        ..PhysicsConfig::default()
    });
    let up = ports(10);
    let tp = ports(20);
    let ch = |count| FieldLayout::Channels { count };
    w.declare_field(up.emit, ch(4), FieldMode::Replace)
        .expect("emit");
    w.declare_field(up.surface, ch(2), FieldMode::Replace)
        .expect("s");
    w.declare_field(up.land, ch(1), FieldMode::Sum).expect("l");
    w.declare_field(tp.surface, ch(2 * N * N), FieldMode::Replace)
        .expect("s");
    w.declare_field(tp.land, ch(N * N), FieldMode::Sum)
        .expect("l");
    let mut dry = upper_film();
    assert!(dry.set_initial_depth(0, 0, 0));
    w.add_participant(Box::new(dry)).expect("upper");
    w.add_participant(Box::new(target)).expect("target");
    w.add_participant(Box::new(spray)).expect("spray");
    let mut floor_at = None;
    for n in 1..=140u32 {
        w.step(h()).expect("step");
        let v = spray_view(&w.participant_state(2).expect("spray"));
        if v.floor > 0 && floor_at.is_none() {
            floor_at = Some(n);
        }
    }
    let v = spray_view(&w.participant_state(2).expect("spray"));
    assert_eq!(
        (v.landed, v.floor, v.escaped, v.parcels.len()),
        (7, 11 + 13 + 17, 0, 0)
    );
    let t_floor = (2.0 * 1.5 / G).sqrt() * H_DEN as f64;
    let fa = f64::from(floor_at.expect("floor"));
    assert!(
        fa >= t_floor && fa < t_floor + 1.0,
        "floor at {fa}, closed form {t_floor}"
    );
    let (initial, deposits, outflow, held) = film_ledger(&w.participant_state(1).expect("target"));
    assert_eq!((deposits, outflow, held), (7, 0, initial + 7));
}
