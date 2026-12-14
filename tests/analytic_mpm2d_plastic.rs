//! Closed-form oracles of the two materials that forget their shape
//! ([`alice_physics_core::mpm2d::Mpm2dModel::Fluid`] and the von Mises yield,
//! [`alice_physics_core::mpm2d::VonMises`]).
//!
//! Plastic (von Mises on the Hencky strain, 2D): with `F = R S` and `σ1 ≥ σ2` the eigenvalues
//! of `S`, the largest shear of the Hencky Kirchhoff stress is `q = μ (ln σ1 − ln σ2)`; the
//! material yields where `q > τ_Y`, so `ln σ1 − ln σ2 ≤ k = τ_Y / μ` holds after every step and
//! the largest in-plane principal stress difference (the uniaxial stress) is capped at
//! `2 τ_Y`.
//!
//! 1. Below the yield the plastic material is the elastic one bit for bit (the yield is
//!    never applied), and its self-weight column settles by the plane strain bar value
//!    `ρ g H² (1 − ν²) / (2 E)` within 5 % (the time average over whole periods, the same
//!    bound as the elastic column's oracle).
//! 2. Above the yield a column slumps. Static bound: on a frictionless ground the part left
//!    of any section balances horizontally only if `σ_xx` averages to 0 over the depth
//!    (no shear on the ground, a free top), and the yield holds `|σ_xx − σ_yy| ≤ 2 τ_Y` at
//!    each point; `σ_yy = −ρ g (h − y)` averages to `−ρ g h / 2`, so a column at rest has
//!    `ρ g h / 2 ≤ 2 τ_Y`: `h ≤ 4 τ_Y / (ρ g)`, plus one cell (the stress is resolved per
//!    cell). With `τ_Y = ρ g H / 8` that is `H / 2 + Δx`, and it does slump (below 0.8 H).
//!    Error side, heuristic, not derived: the slumped column keeps `h ≥ 0.1 H` (a model that
//!    spreads to a flat puddle fails it).
//! 3. During the slump no particle's stretch ratio exceeds `e^k`: `σ1 / σ2` computed in f64
//!    from each particle's `F` (an independent closed-form 2×2 singular value
//!    decomposition) stays at most `e^k (1 + 2⁻³⁸)` after every step. The bound counts the
//!    rounding: the clamp divides by `r = σ1 − σ2 ≥ (e^k − 1) σ2`, and the yield is refused
//!    below `k = 2⁻²⁴`, so `1/r` lifts `Q64.64`'s `2⁻⁶⁴` to at most `2⁻⁴⁰` per operation, four
//!    operations deep; the f64 decomposition adds `2⁻⁵²` per operation, below that.
//!
//! Fluid (the deformation gradient keeps only its area change, `F ← √J I`, and the stress is
//! the pressure `τ = K (J − 1) J I`, `K = λ + μ` the plane strain bulk modulus):
//!
//! 4. A block given a simple shear flow `v = (s (y − y_c), 0)` with no gravity keeps
//!    shearing at the same rate and never returns: APIC carries an affine field exactly and
//!    the shear does not change the area, so every particle moves at its start velocity,
//!    `x_n = x_0 + n Δt v_0`, to 1e-12 m (each particle starts with `C = ∇v`, set through
//!    the snapshot: a particle added at `C = 0` carries no affine field in the first
//!    transfer, and its block's edges then change area). The elastic block in the same flow turns back (its
//!    deviation from the free path exceeds 1e-4 m), so the scene sees the shape memory.
//!    Every fluid particle's `F` is `√J I` bit for bit at the end.
//! 5. Hydrostatic: a fluid column in a box under gravity. The particle pressures of a fluid
//!    of `J` only are layered (half-cell bins alternate by up to about 500 Pa), so the
//!    readout is the identity the method balances exactly: `y_i` times the internal force
//!    `f_i = −Σ_p A⁰_p τ_p (4/Δx²) w_ip (x_i − x_p)` summed over the nodes is
//!    `−Σ_p A⁰_p τ_yy,p = Σ_p p_p J_p A⁰_p` (the quadratic B-spline moments
//!    `Σ_i w_ip (y_i − y_p) = 0` and `Σ_i w_ip (y_i − y_p)² = Δx²/4`), and `Σ_i y_i m_i =
//!    Σ_p m_p y_p`; so the nodes' balance gives `Σ p J A⁰ = M g ȳ + Σ m y a_y − y_g F_ground`,
//!    `y_g` the height of the ground's force, weighted over the nodes it acts on: the nodes
//!    at or below the ground (`src/mpm2d.rs`, the grid step's `y <= g` test), which a
//!    particle's stencil reaches down to one cell below it, so `y_g ∈ [ground − Δx,
//!    ground]`. Averaged over the last second of two, `⟨Σ m y a_y⟩ = [Σ m y v_y] / T −
//!    ⟨Σ m v_y²⟩` and `⟨F_ground⟩ = M g + [P_y] / T` are taken from the run. And the depth
//!    profile: the pressure averaged in two-cell bins is within 500 Pa (the measured
//!    layering) of `ρ g (h − y)`, `h` the time-averaged top plus a quarter cell.
//! 6. Refused: the implicit step on a yield or the fluid (nothing changed); a yield stress `≤ 0` or with `τ_Y / μ < 2⁻²⁴` (the floor of the bound above), a yield with a Maxwell branch, a yield with the fluid;
//!    the yield and the fluid are part of the snapshot and the digest, and a restored
//!    snapshot replays bit for bit.
#![allow(
    clippy::disallowed_methods,
    reason = "analytic reference: closed forms are evaluated in f64, never by the code under test"
)]

use alice_physics_core::math::Fix128;
use alice_physics_core::mpm2d::{
    ImplicitSolve, Maxwell, Mpm2d, Mpm2dConfig, Mpm2dError, Mpm2dMaterial, Mpm2dModel, VonMises,
};

fn fx(v: f64) -> Fix128 {
    Fix128::from_f64(v)
}

const CELL: f64 = 0.01;
const E: f64 = 1.0e5;
const NU: f64 = 0.3;
const RHO: f64 = 1000.0;
const G: f64 = 9.81;
const W: f64 = 0.04;
const H: f64 = 0.1;
const GROUND: f64 = 0.05;

fn mu() -> f64 {
    E / (2.0 * (1.0 + NU))
}

fn bulk() -> f64 {
    E * NU / ((1.0 + NU) * (1.0 - 2.0 * NU)) + mu()
}

fn bar_speed() -> f64 {
    (E / ((1.0 - NU * NU) * RHO)).sqrt()
}

fn dt() -> f64 {
    CELL / bar_speed() / 3.0
}

fn material(model: Mpm2dModel, plastic: Option<f64>) -> Mpm2dMaterial {
    Mpm2dMaterial::new(fx(E), fx(NU), fx(RHO), model)
        .with_plastic(plastic.map(|t| VonMises::new(fx(t))))
}

fn world(m: Mpm2dMaterial, gravity: f64, ground: Option<f64>, nodes: [usize; 2]) -> Mpm2d {
    Mpm2d::new(
        Mpm2dConfig {
            origin: [Fix128::ZERO, Fix128::ZERO],
            cell: fx(CELL),
            nodes,
            gravity: [Fix128::ZERO, fx(-gravity)],
            dt: fx(dt()),
            ground: ground.map(fx),
        },
        m,
    )
    .expect("a valid world")
}

/// 2 × 2 particles per cell over `[x0, x0 + w] × [y0, y0 + h]`
fn block(world: &mut Mpm2d, x0: f64, y0: f64, w: f64, h: f64, v: impl Fn(f64, f64) -> [f64; 2]) {
    let nx = (w / CELL).round() as usize * 2;
    let ny = (h / CELL).round() as usize * 2;
    for i in 0..nx {
        for j in 0..ny {
            let x = x0 + (i as f64 + 0.5) * CELL / 2.0;
            let y = y0 + (j as f64 + 0.5) * CELL / 2.0;
            let [vx, vy] = v(x, y);
            world.add_particle([fx(x), fx(y)], [fx(vx), fx(vy)], fx(CELL * CELL / 4.0));
        }
    }
}

/// the singular values `(σ1, σ2)`, `σ1 ≥ σ2`, of a 2×2 matrix in f64, closed form:
/// `σ1,2 = (√((a+d)² + (c−b)²) ± √((a−d)² + (b+c)²)) / 2` for `[[a, b], [c, d]]`
fn singular_values(f: [[Fix128; 2]; 2]) -> (f64, f64) {
    let (a, b, c, d) = (
        f[0][0].to_f64(),
        f[0][1].to_f64(),
        f[1][0].to_f64(),
        f[1][1].to_f64(),
    );
    let p = ((a + d).powi(2) + (c - b).powi(2)).sqrt();
    let q = ((a - d).powi(2) + (b + c).powi(2)).sqrt();
    ((p + q) / 2.0, (p - q) / 2.0)
}

fn column(m: Mpm2dMaterial, h: f64) -> Mpm2d {
    // wide enough for a slumped column to spread
    let mut w = world(m, G, Some(GROUND), [100, 24]);
    block(&mut w, 0.48, GROUND, W, h, |_, _| [0.0, 0.0]);
    w
}

fn top(w: &Mpm2d) -> f64 {
    w.particles()
        .iter()
        .map(|p| p.x[1].to_f64())
        .fold(f64::MIN, f64::max)
}

#[test]
fn below_the_yield_the_plastic_material_is_the_elastic_one() {
    // the base's largest shear under the self-weight is ρ g H / 2, twice that while the load
    // swings: a yield of 4 ρ g H / 2 is never reached
    let tau_y = 4.0 * RHO * G * H / 2.0;
    for model in [Mpm2dModel::FixedCorotated, Mpm2dModel::NeoHookean] {
        let mut elastic = column(material(model, None), H);
        let mut plastic = column(material(model, Some(tau_y)), H);
        let top0 = top(&plastic);
        let period = 4.0 * H / bar_speed();
        let per = (period / dt()).round() as usize;
        let mut hist = Vec::new();
        for _ in 0..10 * per {
            elastic.step().expect("elastic step");
            plastic.step().expect("plastic step");
            hist.push(top0 - top(&plastic));
        }
        assert_eq!(
            elastic.particles(),
            plastic.particles(),
            "{model:?}: below the yield the particles are the elastic ones bit for bit"
        );
        let tail = &hist[hist.len() - 8 * per..];
        let mean = tail.iter().sum::<f64>() / tail.len() as f64;
        let want = RHO * G * H * H * (1.0 - NU * NU) / (2.0 * E);
        assert!(
            (mean - want).abs() < 0.05 * want,
            "{model:?}: settlement {mean:.4e} m vs the plane strain bar value {want:.4e} m"
        );
    }
}

/// the slumping column: `4 τ_Y / (ρ g) = H / 2`
fn slump_yield() -> f64 {
    RHO * G * H / 8.0
}

#[test]
fn above_the_yield_a_column_slumps_below_the_static_bound() {
    let tau_y = slump_yield();
    let bound = 4.0 * tau_y / (RHO * G);
    for model in [Mpm2dModel::FixedCorotated, Mpm2dModel::NeoHookean] {
        let mut w = column(material(model, Some(tau_y)), H);
        let k = tau_y / mu();
        let steps = (0.6 / dt()).round() as usize;
        let mut compared = 0usize;
        for _ in 0..steps {
            w.step().expect("the step succeeds");
            for p in w.particles() {
                let (s1, s2) = singular_values(p.f);
                assert!(
                    s1 / s2 <= k.exp() * (1.0 + 2f64.powi(-38)),
                    "{model:?}: stretch ratio {} over the yield's {}",
                    s1 / s2,
                    k.exp()
                );
                compared += 1;
            }
        }
        assert!(compared > 0, "no particle compared");
        let height = top(&w) - GROUND + CELL / 4.0;
        assert!(
            height <= bound + CELL,
            "{model:?}: settled height {height:.4} m over the static bound {bound:.4} m + a cell"
        );
        assert!(
            height < 0.8 * H,
            "{model:?}: the column did not slump ({height:.4} m)"
        );
        // heuristic, not derived: a flat puddle fails it
        assert!(
            height >= 0.1 * H,
            "{model:?}: the column spread flat ({height:.4} m, heuristic floor {:.4} m)",
            0.1 * H
        );
    }
}

/// `world` with every particle's affine velocity set to `c`, through the documented
/// snapshot layout ([`Mpm2d::SNAPSHOT_MAGIC`]: per particle twenty-two `Fix128` after the
/// twelve of the head, C at 6..10): [`Mpm2d::add_particle`] starts a particle at `C = 0`
fn with_affine(world: &Mpm2d, c: [[f64; 2]; 2]) -> Mpm2d {
    let mut snap = world.snapshot();
    for i in 0..world.particles().len() {
        for (q, x) in [c[0][0], c[0][1], c[1][0], c[1][1]].into_iter().enumerate() {
            let at = 6 + 16 * (12 + 22 * i + 6 + q);
            let v = fx(x);
            snap[at..at + 8].copy_from_slice(&v.hi.to_le_bytes());
            snap[at + 8..at + 16].copy_from_slice(&v.lo.to_le_bytes());
        }
    }
    let back = Mpm2d::restore(&snap).expect("the edited snapshot restores");
    assert!(back.particles().iter().all(|p| p.c[0][1] == fx(c[0][1])));
    back
}

#[test]
fn a_sheared_fluid_block_keeps_shearing_and_never_returns() {
    let s = 1.0;
    let (x0, y0) = (0.18, 0.18);
    let yc = y0 + 0.02;
    let steps = 300;
    let run = |model: Mpm2dModel| {
        let mut w = world(material(model, None), 0.0, None, [40, 40]);
        block(&mut w, x0, y0, 0.04, 0.04, |_, y| [s * (y - yc), 0.0]);
        // the flow's gradient on every particle, so the first transfer carries it too
        let mut w = with_affine(&w, [[0.0, s], [0.0, 0.0]]);
        let start: Vec<([f64; 2], [f64; 2])> = w
            .particles()
            .iter()
            .map(|p| {
                (
                    [p.x[0].to_f64(), p.x[1].to_f64()],
                    [p.v[0].to_f64(), p.v[1].to_f64()],
                )
            })
            .collect();
        for _ in 0..steps {
            w.step().expect("the step succeeds");
        }
        if model == Mpm2dModel::Fluid {
            // the fluid keeps only the area change: F = √J I, bit for bit
            for p in w.particles() {
                assert!(
                    p.f[0][1] == Fix128::ZERO
                        && p.f[1][0] == Fix128::ZERO
                        && p.f[0][0] == p.f[1][1],
                    "a fluid particle kept a shape: F = {:?}",
                    p.f
                );
            }
        }
        let t = steps as f64 * dt();
        w.particles()
            .iter()
            .zip(&start)
            .map(|(p, (x, v))| {
                let dx = p.x[0].to_f64() - (x[0] + t * v[0]);
                let dy = p.x[1].to_f64() - (x[1] + t * v[1]);
                dx.hypot(dy)
            })
            .fold(0.0, f64::max)
    };
    let fluid = run(Mpm2dModel::Fluid);
    assert!(
        fluid < 1e-12,
        "fluid off the free shear path by {fluid:.3e} m"
    );
    let elastic = run(Mpm2dModel::FixedCorotated);
    assert!(
        elastic > 1e-4,
        "the elastic block stays on the free path ({elastic:.3e} m): the scene sees no shape memory"
    );
}

/// a box `[x0, x1]` above the ground: the distance to its side walls, normal into the box
fn box_walls(x0: f64, x1: f64) -> impl Fn([Fix128; 2]) -> (Fix128, [Fix128; 2]) {
    move |p| {
        let x = p[0].to_f64();
        if x - x0 < x1 - x {
            (fx(x - x0), [Fix128::ONE, Fix128::ZERO])
        } else {
            (fx(x1 - x), [-Fix128::ONE, Fix128::ZERO])
        }
    }
}

#[test]
fn a_fluid_column_in_a_box_has_the_hydrostatic_pressure() {
    let (x0, x1) = (0.15, 0.23);
    let mut w = world(material(Mpm2dModel::Fluid, None), G, Some(GROUND), [40, 40]);
    w.set_walls(box_walls(x0, x1), Fix128::ZERO)
        .expect("valid walls");
    block(
        &mut w,
        x0 + CELL,
        GROUND,
        x1 - x0 - 2.0 * CELL,
        H,
        |_, _| [0.0, 0.0],
    );
    let k = bulk();
    let steps = (2.0 / dt()).round() as usize;
    let from = steps / 2;
    let mass: f64 = w.particles().iter().map(|p| p.mass.to_f64()).sum();
    let sums = |w: &Mpm2d| {
        w.particles().iter().fold((0.0, 0.0), |(myv, pv), p| {
            let (m, y, v) = (p.mass.to_f64(), p.x[1].to_f64(), p.v[1].to_f64());
            (myv + m * y * v, pv + m * v)
        })
    };
    let (mut lhs, mut mgy, mut mvv, mut tops, mut count) = (0.0, 0.0, 0.0, 0.0, 0usize);
    let mut start = (0.0, 0.0);
    let mut bins = [(0.0f64, 0usize); 8];
    for n in 0..steps {
        w.step().expect("the step succeeds");
        if n + 1 == from {
            start = sums(&w);
        }
        if n + 1 > from {
            let top = w
                .particles()
                .iter()
                .map(|p| p.x[1].to_f64())
                .fold(f64::MIN, f64::max);
            tops += top;
            for p in w.particles() {
                let f = p.f;
                let j = f[0][0].to_f64() * f[1][1].to_f64() - f[0][1].to_f64() * f[1][0].to_f64();
                let pr = -k * (j - 1.0);
                let (m, y, v) = (p.mass.to_f64(), p.x[1].to_f64(), p.v[1].to_f64());
                lhs += pr * j * p.area0.to_f64();
                mgy += m * G * y;
                mvv += m * v * v;
                let b = (((y - GROUND) / (2.0 * CELL)) as usize).min(bins.len() - 1);
                bins[b].0 += pr;
                bins[b].1 += 1;
            }
            count += 1;
        }
    }
    assert!(count > 0, "nothing averaged");
    let c = count as f64;
    let t = c * dt();
    let end = sums(&w);
    let (lhs, mgy, mvv) = (lhs / c, mgy / c, mvv / c);
    let mya = (end.0 - start.0) / t - mvv;
    let ground_force = mass * G + (end.1 - start.1) / t;
    let y_g = (mgy + mya - lhs) / ground_force;
    assert!(
        (GROUND - CELL - 1e-9..=GROUND + 1e-9).contains(&y_g),
        "the ground's force acts at {y_g:.5} m, outside [{:.3}, {GROUND}] (Σ p J A⁰ {lhs:.4})",
        GROUND - CELL
    );
    let h = tops / c + CELL / 4.0;
    let mut profiled = 0;
    for (b, (s, n)) in bins.iter().enumerate() {
        let y = GROUND + (b as f64 + 0.5) * 2.0 * CELL;
        if *n == 0 || y > h - CELL {
            continue;
        }
        let (got, want) = (s / *n as f64, RHO * G * (h - y));
        assert!(
            (got - want).abs() <= 500.0,
            "bin at {y:.3} m: pressure {got:.1} Pa vs ρ g (h − y) {want:.1} Pa"
        );
        profiled += 1;
    }
    assert!(profiled >= 3, "only {profiled} bins profiled");
}

#[test]
fn invalid_yields_are_refused() {
    let cfg = Mpm2dConfig {
        origin: [Fix128::ZERO, Fix128::ZERO],
        cell: fx(CELL),
        nodes: [8, 8],
        gravity: [Fix128::ZERO, Fix128::ZERO],
        dt: fx(dt()),
        ground: None,
    };
    for t in [0.0, -1.0] {
        assert_eq!(
            Mpm2d::new(cfg, material(Mpm2dModel::NeoHookean, Some(t))).err(),
            Some(Mpm2dError::Invalid("plastic.yield_stress")),
            "yield {t}"
        );
    }
    // the floor: τ_Y / μ = 2⁻²⁵ is refused, 2⁻²³ is a world
    assert_eq!(
        Mpm2d::new(
            cfg,
            material(Mpm2dModel::NeoHookean, Some(mu() * 2f64.powi(-25)))
        )
        .err(),
        Some(Mpm2dError::Invalid("plastic.yield_stress"))
    );
    assert!(Mpm2d::new(
        cfg,
        material(Mpm2dModel::NeoHookean, Some(mu() * 2f64.powi(-23)))
    )
    .is_ok());
    let mut with_branch = material(Mpm2dModel::NeoHookean, Some(100.0));
    with_branch.maxwell = Some(Maxwell {
        fraction: fx(0.5),
        relaxation_time: fx(0.1),
    });
    assert_eq!(
        Mpm2d::new(cfg, with_branch).err(),
        Some(Mpm2dError::Invalid("plastic: maxwell"))
    );
    assert_eq!(
        Mpm2d::new(cfg, material(Mpm2dModel::Fluid, Some(100.0))).err(),
        Some(Mpm2dError::Invalid("plastic: fluid"))
    );
    let mut fluid_branch = material(Mpm2dModel::Fluid, None);
    fluid_branch.maxwell = with_branch.maxwell;
    assert_eq!(
        Mpm2d::new(cfg, fluid_branch).err(),
        Some(Mpm2dError::Invalid("fluid: maxwell"))
    );
}

#[test]
fn the_implicit_step_refuses_the_yield_and_the_fluid_and_changes_nothing() {
    for (m, why) in [
        (
            material(Mpm2dModel::NeoHookean, Some(slump_yield())),
            "implicit: plastic",
        ),
        (material(Mpm2dModel::Fluid, None), "implicit: fluid"),
    ] {
        let mut w = column(m, H);
        let before = w.state_digest();
        assert_eq!(
            w.step_implicit(&ImplicitSolve::default()).err(),
            Some(Mpm2dError::Invalid(why))
        );
        assert_eq!(
            w.state_digest(),
            before,
            "{why}: a refused step changed the world"
        );
    }
}

#[test]
fn the_yield_and_the_fluid_are_in_the_digest_and_replay_from_a_snapshot() {
    let tau_y = slump_yield();
    let elastic = column(material(Mpm2dModel::NeoHookean, None), H);
    let plastic = column(material(Mpm2dModel::NeoHookean, Some(tau_y)), H);
    let other = column(material(Mpm2dModel::NeoHookean, Some(2.0 * tau_y)), H);
    let fluid = column(material(Mpm2dModel::Fluid, None), H);
    let d = [
        elastic.state_digest(),
        plastic.state_digest(),
        other.state_digest(),
        fluid.state_digest(),
    ];
    for i in 0..d.len() {
        for j in i + 1..d.len() {
            assert_ne!(d[i], d[j], "worlds {i} and {j} share a digest");
        }
    }
    for mut w in [plastic, fluid] {
        for _ in 0..200 {
            w.step().expect("step");
        }
        let mut back = Mpm2d::restore(&w.snapshot()).expect("the snapshot restores");
        assert_eq!(back.state_digest(), w.state_digest());
        for _ in 0..200 {
            w.step().expect("step");
            back.step().expect("step");
        }
        assert_eq!(back.state_digest(), w.state_digest(), "the replay drifts");
    }
}

/// The state digests of a yielding slump and a fluid column after 300 steps, pinned
/// (change detector: the clamp's contract, `b` the mean of the off-diagonals, and the fluid's
/// pressure; the native and wasm runs must print the same).
#[test]
fn a_yielding_and_a_fluid_run_end_in_the_pinned_states() {
    let hex = |d: [u8; 32]| d.iter().map(|b| format!("{b:02x}")).collect::<String>();
    let runs = [
        (
            material(Mpm2dModel::NeoHookean, Some(slump_yield())),
            "3ab0beb6c0e9c70eaca6dad992f9c3c720ba59fb9239cb8ffd818cd526f7c2ef",
        ),
        (
            material(Mpm2dModel::Fluid, None),
            "49a0f79fc707b23770e61f5b28f09c4bebe94f08fddf7b698165570f173942af",
        ),
    ];
    for (m, want) in runs {
        let mut w = column(m, H);
        let mut yielded = false;
        for _ in 0..300 {
            w.step().expect("step");
            if let Some(v) = m.plastic {
                let k = v.yield_stress.to_f64() / mu();
                yielded |= w.particles().iter().any(|p| {
                    let (s1, s2) = singular_values(p.f);
                    s1 / s2 >= k.exp() * (1.0 - 1e-9)
                });
            }
        }
        if m.plastic.is_some() {
            assert!(yielded, "the pinned yield run never reaches the yield");
        }
        assert_eq!(hex(w.state_digest()), want, "{:?}", m.model);
    }
}
