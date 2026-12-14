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
//! 2. Above the yield a column slumps until the base carries at most the cap: a column of
//!    height `h` on a frictionless ground under its own weight has `σ_yy − σ_xx = ρ g h` at
//!    the base, so the settled height is at most `h* = 2 τ_Y / (ρ g)` plus one cell (the
//!    stress is resolved per cell); and it does slump (below 0.8 of the start).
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
//!    `x_n = x_0 + n Δt v_0`, to 1e-12 m. The elastic block in the same flow turns back (its
//!    deviation from the free path exceeds 1e-4 m), so the scene sees the shape memory.
//! 5. Hydrostatic: a fluid column in a box under gravity, at rest on average: the pressure
//!    `p = −K (J − 1)` read from the particles falls with height at the rate `ρ g`. The
//!    slope of the least-squares line of `p` against `y`, averaged over the last half of the
//!    run, is within `3 ρ g H / K + 5 %` of `−ρ g`: the column's density rises by up to
//!    `ρ g H / K` at its base, and the time average over the sloshing is held to the 5 % of
//!    the elastic column's oracle.
//!
//! 6. Refused: a yield stress `≤ 0` or with `τ_Y / μ < 2⁻²⁴` (the floor of the bound above), a yield with a Maxwell branch, a yield with the fluid;
//!    the yield and the fluid are part of the snapshot and the digest, and a restored
//!    snapshot replays bit for bit.
#![allow(
    clippy::disallowed_methods,
    reason = "analytic reference: closed forms are evaluated in f64, never by the code under test"
)]

use alice_physics_core::math::Fix128;
use alice_physics_core::mpm2d::{
    Maxwell, Mpm2d, Mpm2dConfig, Mpm2dError, Mpm2dMaterial, Mpm2dModel, VonMises,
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
    Mpm2dMaterial {
        youngs: fx(E),
        poisson: fx(NU),
        density: fx(RHO),
        model,
        maxwell: None,
        plastic: plastic.map(|t| VonMises {
            yield_stress: fx(t),
        }),
    }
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
    let mut w = world(m, G, Some(GROUND), [40, 40]);
    block(&mut w, 0.15, GROUND, W, h, |_, _| [0.0, 0.0]);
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

/// the slumping column: a yield that holds a column of half the start height
fn slump_yield() -> f64 {
    RHO * G * (H / 2.0) / 2.0
}

#[test]
fn above_the_yield_a_column_slumps_to_the_cap_height() {
    let tau_y = slump_yield();
    let h_star = 2.0 * tau_y / (RHO * G);
    for model in [Mpm2dModel::FixedCorotated, Mpm2dModel::NeoHookean] {
        let mut w = column(material(model, Some(tau_y)), H);
        let k = tau_y / mu();
        let steps = (0.4 / dt()).round() as usize;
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
            height <= h_star + CELL,
            "{model:?}: settled height {height:.4} m over the cap height {h_star:.4} m + a cell"
        );
        assert!(
            height < 0.8 * H,
            "{model:?}: the column did not slump ({height:.4} m of {H} m)"
        );
    }
}

#[test]
fn a_sheared_fluid_block_keeps_shearing_and_never_returns() {
    let s = 1.0;
    let (x0, y0) = (0.18, 0.18);
    let yc = y0 + 0.02;
    let flow = |_: f64, y: f64| [s * (y - yc), 0.0];
    let steps = 300;
    let run = |model: Mpm2dModel| {
        let mut w = world(material(model, None), 0.0, None, [40, 40]);
        block(&mut w, x0, y0, 0.04, 0.04, flow);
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
    let steps = (0.6 / dt()).round() as usize;
    let mut slopes = Vec::new();
    for n in 0..steps {
        w.step().expect("the step succeeds");
        if n >= steps / 2 {
            let pts: Vec<(f64, f64)> = w
                .particles()
                .iter()
                .map(|p| {
                    let j = p.f[0][0].to_f64() * p.f[1][1].to_f64()
                        - p.f[0][1].to_f64() * p.f[1][0].to_f64();
                    (p.x[1].to_f64(), -k * (j - 1.0))
                })
                .collect();
            let nn = pts.len() as f64;
            let my = pts.iter().map(|q| q.0).sum::<f64>() / nn;
            let mp = pts.iter().map(|q| q.1).sum::<f64>() / nn;
            let sxy: f64 = pts.iter().map(|q| (q.0 - my) * (q.1 - mp)).sum();
            let sxx: f64 = pts.iter().map(|q| (q.0 - my).powi(2)).sum();
            slopes.push(sxy / sxx);
        }
    }
    assert!(!slopes.is_empty(), "no slope measured");
    let slope = slopes.iter().sum::<f64>() / slopes.len() as f64;
    let want = -RHO * G;
    let tol = 3.0 * RHO * G * H / k + 0.05;
    assert!(
        (slope / want - 1.0).abs() <= tol,
        "pressure slope {slope:.2} Pa/m vs −ρ g {want:.2} Pa/m (bound {tol:.3} of it)"
    );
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
