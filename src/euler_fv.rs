//! One-dimensional compressible Euler equations, finite-volume method.
//!
//! The first stage of an explicit shock-capturing hydrocode: the conservation
//! laws
//!
//! ```text
//! ∂U/∂t + ∂F(U)/∂x = 0,   U = (ρ, ρu, E),   F = (ρu, ρu² + p, u(E + p))
//! E = p/(γ − 1) + ½ρu²     (ideal gas, constant γ)
//! ```
//!
//! are advanced on a uniform grid of `N` cells of width `Δx`:
//!
//! ```text
//! U_i^{n+1} = U_i^n − (Δt/Δx) (F_{i+½} − F_{i−½})
//! ```
//!
//! with the interface flux `F_{i+½}` from a Riemann solver.
//!
//! [`crate::compressible`] holds the closed forms (ideal-gas relations, the
//! normal-shock jump, Riemann invariants); this module is the solver that
//! marches a flow field in time. The two meet in the oracle
//! `tests/analytic_euler_fv.rs::stationary_shock_matches_normal_shock_jump`.
//!
//! # Units — non-dimensional (recommended), and why
//!
//! The solver has no unit system of its own: only `γ` and the ratios
//! `Δt/Δx` and `p/ρ` enter it. Give it **non-dimensional** variables:
//! `ρ/ρ₀`, `p/p₀`, `u/√(p₀/ρ₀)`, `x/L`, `t·√(p₀/ρ₀)/L` for a reference state
//! `(ρ₀, p₀)` and length `L`. The reason is the number format: [`Fix128`] is
//! Q64.64, whose resolution is the *absolute* constant `2⁻⁶⁴ ≈ 5.4e-20` with
//! no exponent, so a quantity keeps about `64 + log₂|x|` significant bits.
//! Scaled to order 1, every state variable keeps about 64 bits; in SI the same
//! flow mixes `p ≈ 10⁵ Pa` with `ρ ≈ 1 kg/m³` and a `Δt` of microseconds, and
// LIMITATION(COV-SHOCK-087): a strong rarefaction drives `p` towards 0, where an SI value would keep only the bits above `2⁻⁶⁴` (a pressure of `10⁻¹⁰ Pa` keeps ≈ 31)
//! a strong rarefaction drives `p` towards 0, where an SI value would keep
//! only the bits above `2⁻⁶⁴` (a pressure of `10⁻¹⁰ Pa` keeps ≈ 31). The range
//! (±9.2e18) is never the issue in this module; precision near zero is. This
//! is the same constraint that forces normalised units in
//! [`crate::maxwell_fdtd`]. Convert at the boundary: `p = p₀ p̂`, etc.
//!
//! # Numerical flux ([`RiemannSolver`])
//!
//! - [`RiemannSolver::Exact`] — Godunov's flux from the exact solution of the
//!   Riemann problem sampled at `x/t = 0`. Toro, *Riemann Solvers and
//!   Numerical Methods for Fluid Dynamics*, 3rd ed. (Springer, 2009), ch. 4:
//!   pressure function `f(p) = f_L(p) + f_R(p) + Δu` and the star velocity
//!   (§4.2, Proposition 4.1), Newton–Raphson iteration started from the
//!   adaptive PVRS / two-rarefaction / two-shock guess (§4.3), sampling of the
//!   complete wave pattern (§4.4–4.5), and the vacuum-generation condition
//!   `(2/(γ−1))(a_L + a_R) ≤ u_R − u_L` (§4.6); the structure follows the
//!   program of §4.9 (`GUESSP`, `PREFUN`, `STARPU`, `SAMPLE`). Godunov's
//!   method itself: Toro ch. 6.
//!   Differences from that program: a Newton iterate that would be negative is
//!   replaced by half the previous iterate (not by the constant `TOLPRE`), the
//!   stopping test is a relative step below `2⁻⁴⁶` (not `10⁻⁶`), and at most
//!   [`MAX_NEWTON_ITERATIONS`] iterations are run before
//!   [`EulerError::RiemannNotConverged`].
//!   Vacuum: when the condition above holds the solution contains a vacuum
//!   region that this solver does not represent, and
//!   [`EulerError::VacuumGenerated`] is returned.
//! - [`RiemannSolver::Hllc`] — the HLLC flux (Toro 3rd ed. §10.4: star
//!   speed `S*`, star states `U*_K` and `F*_K = F_K + S_K (U*_K − U_K)`) with
//!   the Einfeldt wave-speed bounds of Toro §10.5.1:
//!   `S_L = min(u_L − a_L, ũ − ã)`, `S_R = max(u_R + a_R, ũ + ã)` with Roe
//!   averages `ũ`, `H̃`, `ã² = (γ−1)(H̃ − ½ũ²)` (Einfeldt, *SIAM J. Numer.
//!   Anal.* 25 (1988) 294–318; with these bounds HLLC is positively
//!   conservative, Batten, Clarke, Lambert, Causon, *SIAM J. Sci. Comput.* 18
//!   (1997) 1553–1570). These bounds also keep `S_L < 0 < S_R` at a
//!   reflecting wall whatever the impact speed, which is what makes the wall
//!   flux carry exactly zero mass (the pressure-based estimate of Toro §10.5.2
//!   does not: for an impact Mach number above ≈ 1.85 it puts `S_L ≥ 0`).
//!   When `S* = 0` exactly the two star fluxes are averaged, so the flux is the
//!   same whichever side is called left.
//!
//! # Second order ([`Reconstruction`], [`TimeIntegrator`])
//!
//! MUSCL reconstruction in **primitive** variables `(ρ, u, p)` (van Leer,
//! *J. Comput. Phys.* 32 (1979) 101–136; Toro 3rd ed. ch. 13–14): in each
//! cell the slope `σ = φ(Δ₋, Δ₊)` of `Δ₋ = W_i − W_{i−1}`, `Δ₊ = W_{i+1} − W_i`
//! with [`Limiter::Minmod`] (`φ = minmod(Δ₋, Δ₊)`) or [`Limiter::VanLeer`]
//! (`φ = 2Δ₋Δ₊/(Δ₋ + Δ₊)` when `Δ₋Δ₊ > 0`, else 0), and interface states
//! `W_i ± σ/2`. Both limiters keep the reconstructed values between the cell
//! and its neighbour, so a positive `ρ` and `p` stay positive.
//!
//! [`TimeIntegrator::SspRk2`] is the two-stage strong-stability-preserving
//! Runge–Kutta method (Shu & Osher, *J. Comput. Phys.* 77 (1988) 439–471;
//! Gottlieb & Shu, *Math. Comp.* 67 (1998) 73–85):
//! `U¹ = Uⁿ + Δt L(Uⁿ)`, `Uⁿ⁺¹ = ½Uⁿ + ½(U¹ + Δt L(U¹))`. It is applied in the
//! algebraically identical form `Uⁿ⁺¹ = Uⁿ − Δ(½(G⁰ + G¹))` with
//! `G = (Δt/Δx) F` per interface, so that the update stays a flux difference
//! and the conservation below stays exact. MUSCL with
//! [`TimeIntegrator::ForwardEuler`] is allowed but is not a stable pairing for
//! all CFL numbers; use SSP-RK2 with MUSCL.
//!
//! # Time step and boundaries
//!
//! [`EulerFv1d::step`] takes `Δt = C_cfl Δx / max_i(|u_i| + a_i)` with
//! `0 < C_cfl ≤ 1` (Toro 3rd ed. §6.3.2). Boundaries are imposed through two
//! ghost cells on each side: [`Boundary::Transmissive`] (zero-order
//! extrapolation), [`Boundary::ReflectiveWall`] (mirror image with `u → −u`),
//! and [`Boundary::Periodic`] (both ends must be periodic).
//!
//! # Positivity
//!
// LIMITATION(COV-SHOCK-079): A stage that would leave `ρ ≤ 0` or `p ≤ 0` in a cell returns [`EulerError::NonPositiveDensity`] / [`EulerError::NonPositivePressure`] with the cell index, and the state is not changed
//! A stage that would leave `ρ ≤ 0` or `p ≤ 0` in a cell returns
//! [`EulerError::NonPositiveDensity`] / [`EulerError::NonPositivePressure`]
//! with the cell index, and the state is not changed (all stages are computed
//! into scratch storage and committed only when every cell is valid). The
//! same holds for [`EulerError::VacuumGenerated`].
//!
//! # Exactness and symmetry
//!
//! - **Conservation.** `Fix128` addition is an exact integer addition, and the
//!   update subtracts the same interface value from one cell that it adds to
//!   the next, so with periodic boundaries `Σρ`, `Σρu`, `ΣE` are conserved
//!   bit for bit every step. Between reflecting walls the wall flux has zero
//!   mass and energy components exactly, so `Σρ` and `ΣE` are conserved bit
//!   for bit too.
//! - **Mirror symmetry.** [`Fix128`] multiplication rounds to nearest, ties to
//!   even, which is odd in its operands (`(−a)·b = −(a·b)` exactly), and
//!   division truncates toward zero, also odd; every halving here goes through
//!   a sign-symmetric shift (`Fix128::half` is an arithmetic shift, which
//!   floors). With that, the mirrored initial value (cell `i → N−1−i`,
//!   `u → −u`) produces the mirrored solution bit for bit.
//! - **Transcendentals.** `x^e` in the exact solver is `exp(e ln x)` with a
//!   range-reduced Taylor series for `exp` and an `atanh` series for `ln`,
//!   both accurate to about `10⁻¹⁷` and integer-only (deterministic on every
//!   target). [`Fix128::powf_pos`] is not used: it truncates the exponent to
//!   24 fractional bits (relative error ≈ `|ln x|·2⁻²⁴`), which would cap the
//!   star pressure at about `10⁻⁷`.

use crate::math::Fix128;
use crate::world_participant::{
    ObservationSink, Participant, ParticipantFault, ParticipantKind, StateError, StepRule,
    SubstepCtx,
};
use core::ops::{Add, Div, Mul, Neg, Sub};

#[cfg(not(feature = "std"))]
use alloc::vec::Vec;

/// Maximum Newton iterations of the exact Riemann solver.
pub const MAX_NEWTON_ITERATIONS: u32 = 64;

/// Relative Newton step below which the star pressure is accepted (`2⁻⁴⁶`).
const NEWTON_TOL: Fix128 = Fix128::from_raw(0, 1 << 18);

/// Floor of the initial guess (`2⁻²⁰ ≈ 9.5e-7`, the role of Toro's `TOLPRE`).
const GUESS_FLOOR: Fix128 = Fix128::from_raw(0, 1 << 44);

// ============================================================================
// Errors
// ============================================================================

/// Errors of the Euler solver. Every error leaves the solver state unchanged.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EulerError {
    /// No cells (`N = 0`).
    NoCells,
    /// `γ ≤ 1`.
    GammaNotAboveOne,
    /// CFL number not in `(0, 1]`.
    CflOutOfRange,
    /// Cell width `Δx ≤ 0`.
    NonPositiveSpacing,
    /// Time step `Δt ≤ 0` (also returned when the maximum wave speed is so
    /// small that `C_cfl Δx / s_max` is not representable).
    NonPositiveTimeStep,
    /// Exactly one end is [`Boundary::Periodic`].
    PeriodicMismatch,
    /// `ρ ≤ 0` in the cell at `cell` (for a two-state call, 0 = left,
    /// 1 = right; for a single state, 0).
    NonPositiveDensity {
        /// Index of the offending cell / state.
        cell: usize,
    },
    /// `p ≤ 0` in the cell at `cell` (indices as for
    /// [`EulerError::NonPositiveDensity`]).
    NonPositivePressure {
        /// Index of the offending cell / state.
        cell: usize,
    },
    /// The Riemann problem generates vacuum (Toro 3rd ed. §4.6), which the
    /// exact solver does not represent.
    VacuumGenerated,
    /// Newton iteration for the star pressure did not converge within
    /// [`MAX_NEWTON_ITERATIONS`].
    RiemannNotConverged,
}

impl core::fmt::Display for EulerError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::NoCells => write!(f, "euler_fv: no cells"),
            Self::GammaNotAboveOne => write!(f, "euler_fv: gamma must be > 1"),
            Self::CflOutOfRange => write!(f, "euler_fv: CFL number must be in (0, 1]"),
            Self::NonPositiveSpacing => write!(f, "euler_fv: cell width must be > 0"),
            Self::NonPositiveTimeStep => write!(f, "euler_fv: time step must be > 0"),
            Self::PeriodicMismatch => {
                write!(f, "euler_fv: periodic boundary must be used on both ends")
            }
            Self::NonPositiveDensity { cell } => {
                write!(f, "euler_fv: non-positive density in cell {cell}")
            }
            Self::NonPositivePressure { cell } => {
                write!(f, "euler_fv: non-positive pressure in cell {cell}")
            }
            Self::VacuumGenerated => write!(f, "euler_fv: Riemann problem generates vacuum"),
            Self::RiemannNotConverged => {
                write!(f, "euler_fv: star-pressure iteration did not converge")
            }
        }
    }
}

#[cfg(feature = "std")]
impl std::error::Error for EulerError {}

// ============================================================================
// Sign-symmetric arithmetic and transcendentals
// ============================================================================

/// `x/2` rounded toward zero (`half(−x) = −half(x)` exactly).
#[inline]
fn half(x: Fix128) -> Fix128 {
    if x.is_negative() {
        -((-x).half())
    } else {
        x.half()
    }
}

fn min(a: Fix128, b: Fix128) -> Fix128 {
    if a < b {
        a
    } else {
        b
    }
}

fn max(a: Fix128, b: Fix128) -> Fix128 {
    if a > b {
        a
    } else {
        b
    }
}

/// The arithmetic the HLLC flux and the reconstruction are written in: [`Fix128`] as it is
/// (sums and products wrap, a quotient stops at the end of the range), or one that remembers
/// that a result left the range ([`crate::gas_tube`]). A value both give has the same bits.
pub(crate) trait Arith:
    Copy
    + PartialOrd
    + Add<Output = Self>
    + Sub<Output = Self>
    + Mul<Output = Self>
    + Div<Output = Self>
    + Neg<Output = Self>
{
    /// The number `x`
    fn of(x: Fix128) -> Self;
    /// `self / 2` rounded toward zero
    fn halved(self) -> Self;
    /// The square root, 0 for a negative number
    fn root(self) -> Self;
    /// Whether every step on the way here stayed in the range; a comparison of a number that
    /// did not means nothing.
    fn known(self) -> bool;
}

impl Arith for Fix128 {
    #[inline]
    fn of(x: Fix128) -> Self {
        x
    }
    #[inline]
    fn halved(self) -> Self {
        half(self)
    }
    #[inline]
    fn root(self) -> Self {
        self.sqrt()
    }
    #[inline]
    fn known(self) -> bool {
        true
    }
}

/// A primitive state in the arithmetic `A`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Flow<A> {
    pub(crate) rho: A,
    pub(crate) u: A,
    pub(crate) p: A,
}

impl<A: Arith> Flow<A> {
    fn of(w: &Primitive) -> Self {
        Self {
            rho: A::of(w.rho),
            u: A::of(w.u),
            p: A::of(w.p),
        }
    }

    /// `u = ρu/ρ`, `p = (γ−1)(E − ½ ρu·u)`
    pub(crate) fn of_cell(gamma_less_one: A, c: &Conserved) -> Self {
        let (rho, mom) = (A::of(c.rho), A::of(c.mom));
        let u = mom / rho;
        Self {
            rho,
            u,
            p: gamma_less_one * (A::of(c.energy) - (mom * u).halved()),
        }
    }

    fn mirrored(self) -> Self {
        Self { u: -self.u, ..self }
    }

    /// `√(γ p / ρ)`
    fn sound(&self, gamma: A) -> A {
        ((gamma * self.p) / self.rho).root()
    }

    /// `(ρ, ρu, E)`
    fn conserved(&self, gamma: A) -> [A; 3] {
        let mom = self.rho * self.u;
        let energy = self.p / (gamma - A::of(Fix128::ONE)) + (mom * self.u).halved();
        [self.rho, mom, energy]
    }

    /// `(ρu, ρu² + p, u(E + p))` from the state's own [`Self::conserved`]
    fn flux(&self, [_, mom, energy]: &[A; 3]) -> [A; 3] {
        [*mom, *mom * self.u + self.p, self.u * (*energy + self.p)]
    }
}

/// `ln 2`, exact to `2⁻⁶⁴` (same constant as [`Fix128::ln`]).
const LN2: Fix128 = Fix128::from_raw(0, 0xB172_17F7_D1CF_79AC);
/// Natural log of `x > 0` ([`Fix128::ln`]); `x ≤ 0` returns `ln 2⁻⁶⁴` (the
/// log of the smallest positive value).
fn ln_pos(x: Fix128) -> Fix128 {
    if x <= Fix128::ZERO {
        return -(Fix128::from_int(64) * LN2);
    }
    x.ln()
}

/// `eˣ` ([`Fix128::exp`]).
fn exp_fix(x: Fix128) -> Fix128 {
    x.exp()
}

/// `xᵉ` for `x > 0` (any sign of `e`), as `exp(e ln x)` with the product kept
/// at the kernels' precision (one rounding).
fn pow_pos(x: Fix128, e: Fix128) -> Fix128 {
    if x <= Fix128::ZERO {
        return exp_fix((e) * (ln_pos(x)));
    }
    crate::fix128_kernels::pow_exp_ln(x, e)
}

// ============================================================================
// States
// ============================================================================

/// Primitive state `(ρ, u, p)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Primitive {
    /// Density `ρ`.
    pub rho: Fix128,
    /// Velocity `u`.
    pub u: Fix128,
    /// Pressure `p`.
    pub p: Fix128,
}

/// Conserved state `(ρ, ρu, E)` (also used for fluxes, component by component).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Conserved {
    /// Density `ρ` (mass flux `ρu` for a flux).
    pub rho: Fix128,
    /// Momentum `ρu` (momentum flux `ρu² + p` for a flux).
    pub mom: Fix128,
    /// Total energy `E = p/(γ−1) + ½ρu²` (energy flux `u(E + p)` for a flux).
    pub energy: Fix128,
}

impl From<[Fix128; 3]> for Conserved {
    fn from([rho, mom, energy]: [Fix128; 3]) -> Self {
        Self { rho, mom, energy }
    }
}

impl Conserved {
    fn add(self, o: Self) -> Self {
        Self {
            rho: self.rho + o.rho,
            mom: self.mom + o.mom,
            energy: self.energy + o.energy,
        }
    }

    fn sub(self, o: Self) -> Self {
        Self {
            rho: self.rho - o.rho,
            mom: self.mom - o.mom,
            energy: self.energy - o.energy,
        }
    }

    fn scale(self, s: Fix128) -> Self {
        Self {
            rho: ((s) * (self.rho)),
            mom: ((s) * (self.mom)),
            energy: ((s) * (self.energy)),
        }
    }

    fn halved(self) -> Self {
        Self {
            rho: half(self.rho),
            mom: half(self.mom),
            energy: half(self.energy),
        }
    }

    /// Conserved variables of a primitive state (no validation).
    #[must_use]
    pub fn from_primitive(gamma: Fix128, w: &Primitive) -> Self {
        Self::from(Flow::<Fix128>::of(w).conserved(gamma))
    }

    /// Primitive variables: `u = ρu/ρ`, `p = (γ−1)(E − ½ ρu·u)`.
    ///
    /// # Errors
    ///
    /// [`EulerError::NonPositiveDensity`] / [`EulerError::NonPositivePressure`]
    /// with `cell: 0`.
    pub fn to_primitive(&self, gamma: Fix128) -> Result<Primitive, EulerError> {
        to_primitive_at(gamma, self, 0)
    }
}

fn to_primitive_at(gamma: Fix128, c: &Conserved, cell: usize) -> Result<Primitive, EulerError> {
    if c.rho <= Fix128::ZERO {
        return Err(EulerError::NonPositiveDensity { cell });
    }
    let u = c.mom / c.rho;
    let p = (gamma - Fix128::ONE) * (c.energy - half((c.mom) * (u)));
    if p <= Fix128::ZERO {
        return Err(EulerError::NonPositivePressure { cell });
    }
    Ok(Primitive { rho: c.rho, u, p })
}

fn check_state(w: &Primitive, cell: usize) -> Result<(), EulerError> {
    if w.rho <= Fix128::ZERO {
        return Err(EulerError::NonPositiveDensity { cell });
    }
    if w.p <= Fix128::ZERO {
        return Err(EulerError::NonPositivePressure { cell });
    }
    Ok(())
}

fn check_gamma(gamma: Fix128) -> Result<(), EulerError> {
    if gamma <= Fix128::ONE {
        Err(EulerError::GammaNotAboveOne)
    } else {
        Ok(())
    }
}

/// Physical flux `F(W) = (ρu, ρu² + p, u(E + p))`.
#[must_use]
pub fn physical_flux(gamma: Fix128, w: &Primitive) -> Conserved {
    let w = Flow::<Fix128>::of(w);
    Conserved::from(w.flux(&w.conserved(gamma)))
}

// ============================================================================
// Exact Riemann solver (Toro 3rd ed. ch. 4)
// ============================================================================

/// γ-dependent constants `G1..G8` of Toro 3rd ed. §4.9.
#[derive(Clone, Copy, Debug)]
struct GammaConsts {
    g: Fix128,
    g1: Fix128,
    g2: Fix128,
    g3: Fix128,
    g4: Fix128,
    g5: Fix128,
    g6: Fix128,
    g7: Fix128,
    g8: Fix128,
    inv_g: Fix128,
}

impl GammaConsts {
    fn new(g: Fix128) -> Self {
        let one = Fix128::ONE;
        let two = Fix128::from_int(2);
        let gm1 = g - one;
        let gp1 = g + one;
        Self {
            g,
            g1: gm1 / g.double(),
            g2: gp1 / g.double(),
            g3: g.double() / gm1,
            g4: two / gm1,
            g5: two / gp1,
            g6: gm1 / gp1,
            g7: gm1.half(),
            g8: gm1,
            inv_g: one / g,
        }
    }

    fn sound(&self, w: &Primitive) -> Fix128 {
        (((self.g) * (w.p)) / w.rho).sqrt()
    }
}

/// Star region of a Riemann problem: pressure `p*` and velocity `u*` between
/// the left and right waves.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StarState {
    /// Star pressure `p*`.
    pub p: Fix128,
    /// Star (contact) velocity `u*`.
    pub u: Fix128,
    /// Newton iterations used.
    pub iterations: u32,
}

/// `f_K(p)` and `f_K'(p)` (Toro 3rd ed. §4.2, Proposition 4.1; `PREFUN`).
fn prefun(c: &GammaConsts, p: Fix128, w: &Primitive, a: Fix128) -> (Fix128, Fix128) {
    if p <= w.p {
        // rarefaction
        let pr = p / w.p;
        let f = ((c.g4) * (a)) * (pow_pos(pr, c.g1) - Fix128::ONE);
        let fd = pow_pos(pr, -c.g2) / ((w.rho) * (a));
        (f, fd)
    } else {
        // shock
        let ak = c.g5 / w.rho;
        let bk = (c.g6) * (w.p);
        let q = (ak / (bk + p)).sqrt();
        let f = (p - w.p) * (q);
        let fd = (Fix128::ONE - half((p - w.p) / (bk + p))) * (q);
        (f, fd)
    }
}

/// Adaptive initial guess (Toro 3rd ed. §4.3; `GUESSP`): PVRS when the
/// pressure ratio is small and PVRS lies between the data, two-rarefaction
/// when PVRS is below both pressures, two-shock otherwise.
fn guess_pressure(c: &GammaConsts, l: &Primitive, r: &Primitive, al: Fix128, ar: Fix128) -> Fix128 {
    let cup = ((Fix128::ONE.half().half()) * (l.rho + r.rho)) * (al + ar);
    let ppv = max(Fix128::ZERO, half(l.p + r.p) + ((half(l.u - r.u)) * (cup)));
    let pmin = min(l.p, r.p);
    let pmax = max(l.p, r.p);
    let two = Fix128::from_int(2);
    if pmax / pmin <= two && pmin <= ppv && ppv <= pmax {
        ppv
    } else if ppv < pmin {
        // two-rarefaction approximation, written in its L/R-symmetric form
        // p_TR = [(a_L + a_R − ½(γ−1)(u_R − u_L)) / (a_L/p_L^z + a_R/p_R^z)]^{1/z},
        // z = (γ−1)/(2γ) (Toro 3rd ed. §4.3.1); `GUESSP` evaluates the same
        // value through an intermediate velocity, which is not symmetric in
        // the last bit
        let num = (al + ar) - ((c.g7) * (r.u - l.u));
        if num <= Fix128::ZERO {
            return ppv;
        }
        let den = al / pow_pos(l.p, c.g1) + ar / pow_pos(r.p, c.g1);
        pow_pos(num / den, c.g3)
    } else {
        // two-shock approximation
        let gel = ((c.g5 / l.rho) / (((c.g6) * (l.p)) + ppv)).sqrt();
        let ger = ((c.g5 / r.rho) / (((c.g6) * (r.p)) + ppv)).sqrt();
        (((gel) * (l.p)) + ((ger) * (r.p)) - (r.u - l.u)) / (gel + ger)
    }
}

fn check_pair(gamma: Fix128, l: &Primitive, r: &Primitive) -> Result<(), EulerError> {
    check_gamma(gamma)?;
    check_state(l, 0)?;
    check_state(r, 1)
}

/// Exact solution of the Riemann problem `left | right` for the star region.
///
/// # Errors
///
/// [`EulerError::GammaNotAboveOne`], [`EulerError::NonPositiveDensity`] /
/// [`EulerError::NonPositivePressure`] (`cell` 0 = left, 1 = right),
/// [`EulerError::VacuumGenerated`], [`EulerError::RiemannNotConverged`].
pub fn exact_riemann(
    gamma: Fix128,
    left: &Primitive,
    right: &Primitive,
) -> Result<StarState, EulerError> {
    check_pair(gamma, left, right)?;
    star_state(&GammaConsts::new(gamma), left, right)
}

fn star_state(c: &GammaConsts, l: &Primitive, r: &Primitive) -> Result<StarState, EulerError> {
    let al = c.sound(l);
    let ar = c.sound(r);
    let du = r.u - l.u;
    // Pressure positivity condition (Toro 3rd ed. §4.6).
    if ((c.g4) * (al + ar)) <= du {
        return Err(EulerError::VacuumGenerated);
    }
    let mut p = max(guess_pressure(c, l, r, al, ar), GUESS_FLOOR);
    let mut iterations = 0;
    loop {
        if iterations >= MAX_NEWTON_ITERATIONS {
            return Err(EulerError::RiemannNotConverged);
        }
        iterations += 1;
        let (fl, fld) = prefun(c, p, l, al);
        let (fr, frd) = prefun(c, p, r, ar);
        let mut pn = p - (fl + fr + du) / (fld + frd);
        if pn <= Fix128::ZERO {
            pn = p.half();
            if pn.is_zero() {
                // halved down to the resolution: no positive root reachable
                return Err(EulerError::RiemannNotConverged);
            }
        }
        let change = (pn - p).abs().double() / (pn + p);
        p = pn;
        if change <= NEWTON_TOL {
            break;
        }
    }
    let (fl, _) = prefun(c, p, l, al);
    let (fr, _) = prefun(c, p, r, ar);
    Ok(StarState {
        p,
        u: half((l.u + r.u) + (fr - fl)),
        iterations,
    })
}

impl StarState {
    /// The self-similar solution at speed `s = x/t` (Toro 3rd ed. §4.4–4.5;
    /// `SAMPLE`). `left` / `right` and `gamma` must be the ones `self` was
    /// solved from.
    #[must_use]
    pub fn sample(
        &self,
        gamma: Fix128,
        left: &Primitive,
        right: &Primitive,
        s: Fix128,
    ) -> Primitive {
        sample(&GammaConsts::new(gamma), left, right, self, s)
    }
}

fn sample(c: &GammaConsts, l: &Primitive, r: &Primitive, star: &StarState, s: Fix128) -> Primitive {
    let (pm, um) = (star.p, star.u);
    if s <= um {
        let al = c.sound(l);
        if pm <= l.p {
            // left rarefaction
            if s <= l.u - al {
                return *l;
            }
            let ratio = pm / l.p;
            let cml = (al) * (pow_pos(ratio, c.g1));
            if s > um - cml {
                return Primitive {
                    rho: ((l.rho) * (pow_pos(ratio, c.inv_g))),
                    u: um,
                    p: pm,
                };
            }
            let cc = (c.g5) * (al + ((c.g7) * (l.u - s)));
            let ca = cc / al;
            Primitive {
                rho: ((l.rho) * (pow_pos(ca, c.g4))),
                u: ((c.g5) * (al + ((c.g7) * (l.u)) + s)),
                p: ((l.p) * (pow_pos(ca, c.g3))),
            }
        } else {
            // left shock
            let pml = pm / l.p;
            let sl = l.u - ((al) * ((((c.g2) * (pml)) + c.g1).sqrt()));
            if s <= sl {
                return *l;
            }
            Primitive {
                rho: ((l.rho) * ((pml + c.g6) / (((pml) * (c.g6)) + Fix128::ONE))),
                u: um,
                p: pm,
            }
        }
    } else {
        let ar = c.sound(r);
        if pm > r.p {
            // right shock
            let pmr = pm / r.p;
            let sr = r.u + ((ar) * ((((c.g2) * (pmr)) + c.g1).sqrt()));
            if s >= sr {
                return *r;
            }
            Primitive {
                rho: ((r.rho) * ((pmr + c.g6) / (((pmr) * (c.g6)) + Fix128::ONE))),
                u: um,
                p: pm,
            }
        } else {
            // right rarefaction
            if s >= r.u + ar {
                return *r;
            }
            let ratio = pm / r.p;
            let cmr = (ar) * (pow_pos(ratio, c.g1));
            if s < um + cmr {
                return Primitive {
                    rho: ((r.rho) * (pow_pos(ratio, c.inv_g))),
                    u: um,
                    p: pm,
                };
            }
            let cc = (c.g5) * (ar - ((c.g7) * (r.u - s)));
            let ca = cc / ar;
            Primitive {
                rho: ((r.rho) * (pow_pos(ca, c.g4))),
                u: ((c.g5) * (-ar + ((c.g7) * (r.u)) + s)),
                p: ((r.p) * (pow_pos(ca, c.g3))),
            }
        }
    }
}

// ============================================================================
// Numerical fluxes
// ============================================================================

/// Riemann solver used for the interface flux.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RiemannSolver {
    /// Godunov flux from the exact Riemann solution (Toro 3rd ed. ch. 4, 6).
    Exact,
    /// HLLC with Einfeldt wave speeds (Toro 3rd ed. §10.4, §10.5.1).
    Hllc,
}

/// Interface flux `F(left, right)` of the chosen Riemann solver.
///
/// # Errors
///
/// As [`exact_riemann`] for invalid input (`cell` 0 = left, 1 = right);
/// [`EulerError::VacuumGenerated`] / [`EulerError::RiemannNotConverged`] for
/// [`RiemannSolver::Exact`].
pub fn numerical_flux(
    solver: RiemannSolver,
    gamma: Fix128,
    left: &Primitive,
    right: &Primitive,
) -> Result<Conserved, EulerError> {
    check_pair(gamma, left, right)?;
    interface_flux(solver, &GammaConsts::new(gamma), left, right)
}

fn interface_flux(
    solver: RiemannSolver,
    c: &GammaConsts,
    l: &Primitive,
    r: &Primitive,
) -> Result<Conserved, EulerError> {
    match solver {
        RiemannSolver::Exact => {
            let star = star_state(c, l, r)?;
            let w = sample(c, l, r, &star, Fix128::ZERO);
            Ok(physical_flux(c.g, &w))
        }
        RiemannSolver::Hllc => {
            let fan = Fan::<Fix128>::new(c.g, c.g8, &Flow::of(l), &Flow::of(r));
            Ok(Conserved::from(fan.flux()))
        }
    }
}

/// Two states that meet at a face and the fan between them.
pub(crate) struct Fan<A> {
    left: Side<A>,
    right: Side<A>,
}

/// One side of a [`Fan`]: the state, its conserved form and the outermost wave on that side.
struct Side<A> {
    w: Flow<A>,
    u: [A; 3],
    speed: A,
}

impl<A: Arith> Fan<A> {
    /// The wave speeds `S_L ≤ S_R` (Einfeldt's bounds from the Roe averages, Toro 3rd ed.
    /// §10.5.1).
    pub(crate) fn new(gamma: A, gamma_less_one: A, l: &Flow<A>, r: &Flow<A>) -> Self {
        let al = l.sound(gamma);
        let ar = r.sound(gamma);
        let ul = l.conserved(gamma);
        let ur = r.conserved(gamma);
        let sql = l.rho.root();
        let sqr = r.rho.root();
        let den = sql + sqr;
        let ut = ((sql * l.u) + (sqr * r.u)) / den;
        let hl = (ul[2] + l.p) / l.rho;
        let hr = (ur[2] + r.p) / r.rho;
        let ht = ((sql * hl) + (sqr * hr)) / den;
        let square = gamma_less_one * (ht - (ut * ut).halved());
        // the root of a negative number is 0, the root of an unknown one unknown
        let at = square.root();
        Self {
            left: Side {
                w: *l,
                u: ul,
                speed: least(l.u - al, ut - at),
            },
            right: Side {
                w: *r,
                u: ur,
                speed: most(r.u + ar, ut + at),
            },
        }
    }

    /// `(S_L, S_R)`
    pub(crate) fn speeds(&self) -> (A, A) {
        (self.left.speed, self.right.speed)
    }

    /// The HLLC flux through the face (Toro 3rd ed. §10.4). Unknown when a number that decides
    /// which wave the face lies in is.
    pub(crate) fn flux(&self) -> [A; 3] {
        let (l, r) = (&self.left, &self.right);
        let zero = A::of(Fix128::ZERO);
        if !l.speed.known() || !r.speed.known() {
            return [l.speed + r.speed; 3];
        }
        if zero <= l.speed {
            return l.w.flux(&l.u);
        }
        if zero >= r.speed {
            return r.w.flux(&r.u);
        }
        let dl = l.w.rho * (l.speed - l.w.u);
        let dr = r.w.rho * (r.speed - r.w.u);
        let s_star = ((r.w.p - l.w.p) + (l.w.u * dl) - (r.w.u * dr)) / (dl - dr);
        if !s_star.known() {
            return [s_star; 3];
        }
        if s_star > zero {
            l.star_flux(dl, s_star)
        } else if s_star < zero {
            r.star_flux(dr, s_star)
        } else {
            let (a, b) = (l.star_flux(dl, s_star), r.star_flux(dr, s_star));
            [0, 1, 2].map(|k| (a[k] + b[k]).halved())
        }
    }
}

impl<A: Arith> Side<A> {
    /// The flux between this side's wave and the contact, with `d = ρ(S − u)`
    fn star_flux(&self, d: A, s_star: A) -> [A; 3] {
        let (w, u, s) = (&self.w, &self.u, self.speed);
        let outside = w.flux(u);
        // At `S* = u` the star state is the state itself, `U* = (ρ, ρu, E)` (Toro
        // 3rd ed. eq. 10.39 with `S* = u`), so the star flux is the physical flux
        // exactly; computing `k = ρ(S − u)/(S − S*)` through the rounded product and
        // quotient would bring `ρ` back only to within rounding and leave a residual
        // at an isolated contact.
        if s_star == w.u {
            return outside;
        }
        let k = d / (s - s_star);
        let e = u[2] / w.rho + ((s_star - w.u) * (s_star + w.p / d));
        let star = [k, k * s_star, k * e];
        [0, 1, 2].map(|n| outside[n] + s * (star[n] - u[n]))
    }
}

/// The smaller one; unknown when one of the two is
fn least<A: Arith>(a: A, b: A) -> A {
    if !a.known() || (a < b && b.known()) {
        a
    } else {
        b
    }
}

/// The larger one; unknown when one of the two is
fn most<A: Arith>(a: A, b: A) -> A {
    if !a.known() || (a > b && b.known()) {
        a
    } else {
        b
    }
}

// ============================================================================
// Solver configuration
// ============================================================================

/// Slope limiter of the MUSCL reconstruction.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Limiter {
    /// `minmod(a, b)`: the smaller magnitude when `a`, `b` share a sign, else 0.
    Minmod,
    /// van Leer: `2ab/(a + b)` when `ab > 0`, else 0.
    VanLeer,
}

/// Spatial reconstruction.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Reconstruction {
    /// Piecewise constant (first order).
    FirstOrder,
    /// MUSCL, piecewise linear in primitive variables with a limiter.
    Muscl(Limiter),
}

/// Time integration.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TimeIntegrator {
    /// One forward-Euler stage (first order).
    ForwardEuler,
    /// Two-stage SSP Runge–Kutta (second order).
    SspRk2,
}

/// Boundary condition at one end of the domain.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Boundary {
    /// Zero-order extrapolation (waves leave the domain).
    Transmissive,
    /// Reflecting solid wall: mirror image with `u → −u`.
    ReflectiveWall,
    /// Periodic (both ends must be periodic).
    Periodic,
}

/// Configuration of [`EulerFv1d`]. Validated by [`EulerFv1d::new`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EulerConfig {
    /// Ratio of specific heats `γ > 1` (e.g. `compressible::IdealGas::air().gamma`).
    pub gamma: Fix128,
    /// Interface Riemann solver.
    pub solver: RiemannSolver,
    /// Spatial reconstruction.
    pub reconstruction: Reconstruction,
    /// Time integrator.
    pub time: TimeIntegrator,
    /// CFL number `C_cfl ∈ (0, 1]` used by [`EulerFv1d::step`].
    pub cfl: Fix128,
    /// Boundary at `x = 0`.
    pub left: Boundary,
    /// Boundary at `x = N Δx`.
    pub right: Boundary,
}

impl EulerConfig {
    /// First-order Godunov (exact Riemann solver, forward Euler, CFL 0.9,
    /// transmissive ends).
    #[must_use]
    pub fn godunov(gamma: Fix128) -> Self {
        Self {
            gamma,
            solver: RiemannSolver::Exact,
            reconstruction: Reconstruction::FirstOrder,
            time: TimeIntegrator::ForwardEuler,
            cfl: Fix128::from_ratio(9, 10),
            left: Boundary::Transmissive,
            right: Boundary::Transmissive,
        }
    }

    /// Second-order MUSCL + SSP-RK2 with the given solver and limiter
    /// (CFL 0.5, transmissive ends).
    #[must_use]
    pub fn muscl(gamma: Fix128, solver: RiemannSolver, limiter: Limiter) -> Self {
        Self {
            gamma,
            solver,
            reconstruction: Reconstruction::Muscl(limiter),
            time: TimeIntegrator::SspRk2,
            cfl: Fix128::ONE.half(),
            left: Boundary::Transmissive,
            right: Boundary::Transmissive,
        }
    }

    fn validate(&self) -> Result<(), EulerError> {
        check_gamma(self.gamma)?;
        if self.cfl <= Fix128::ZERO || self.cfl > Fix128::ONE {
            return Err(EulerError::CflOutOfRange);
        }
        if (self.left == Boundary::Periodic) != (self.right == Boundary::Periodic) {
            return Err(EulerError::PeriodicMismatch);
        }
        Ok(())
    }
}

// ============================================================================
// Solver
// ============================================================================

/// 1D finite-volume solver of the compressible Euler equations on `N` uniform
/// cells. See the module doc.
#[derive(Clone, Debug)]
pub struct EulerFv1d {
    config: EulerConfig,
    consts: GammaConsts,
    dx: Fix128,
    cells: Vec<Conserved>,
    time: Fix128,
}

/// The limited slope between the differences `a` and `b`; unknown when they, or a number that
/// decides, are.
fn limit<A: Arith>(limiter: Limiter, a: A, b: A) -> A {
    let zero = A::of(Fix128::ZERO);
    if !a.known() || !b.known() {
        return a + b;
    }
    match limiter {
        Limiter::Minmod => {
            if a > zero && b > zero {
                least(a, b)
            } else if a < zero && b < zero {
                most(a, b)
            } else {
                zero
            }
        }
        Limiter::VanLeer => {
            let ab = a * b;
            if !ab.known() || ab > zero {
                (ab + ab) / (a + b)
            } else {
                zero
            }
        }
    }
}

impl EulerFv1d {
    /// A solver with the given cell averages (primitive variables), starting
    /// at `t = 0`.
    ///
    /// # Errors
    ///
    /// [`EulerError::NoCells`], [`EulerError::NonPositiveSpacing`], the
    /// configuration errors ([`EulerError::GammaNotAboveOne`],
    /// [`EulerError::CflOutOfRange`], [`EulerError::PeriodicMismatch`]) and
    /// [`EulerError::NonPositiveDensity`] / [`EulerError::NonPositivePressure`]
    /// with the index of the first invalid cell.
    pub fn new(config: EulerConfig, dx: Fix128, initial: &[Primitive]) -> Result<Self, EulerError> {
        config.validate()?;
        if initial.is_empty() {
            return Err(EulerError::NoCells);
        }
        if dx <= Fix128::ZERO {
            return Err(EulerError::NonPositiveSpacing);
        }
        for (i, w) in initial.iter().enumerate() {
            check_state(w, i)?;
        }
        let cells = initial
            .iter()
            .map(|w| Conserved::from_primitive(config.gamma, w))
            .collect();
        Ok(Self {
            config,
            consts: GammaConsts::new(config.gamma),
            dx,
            cells,
            time: Fix128::ZERO,
        })
    }

    /// Configuration.
    #[must_use]
    pub fn config(&self) -> &EulerConfig {
        &self.config
    }

    /// Cell width `Δx`.
    #[must_use]
    pub fn dx(&self) -> Fix128 {
        self.dx
    }

    /// Simulated time.
    #[must_use]
    pub fn time(&self) -> Fix128 {
        self.time
    }

    /// Cell averages of the conserved variables.
    #[must_use]
    pub fn cells(&self) -> &[Conserved] {
        &self.cells
    }

    /// Cell averages of the primitive variables.
    #[must_use]
    pub fn primitives(&self) -> Vec<Primitive> {
        self.cells.iter().map(|c| self.prim(c)).collect()
    }

    /// Sums `Σρ_i`, `Σ(ρu)_i`, `ΣE_i` (the domain integrals divided by `Δx`).
    #[must_use]
    pub fn totals(&self) -> Conserved {
        self.cells
            .iter()
            .fold(Conserved::default(), |acc, c| acc.add(*c))
    }

    /// Every stored cell is valid (checked by [`Self::new`] and by every
    /// stage before commit), so the conversion cannot fail.
    fn prim(&self, c: &Conserved) -> Primitive {
        let u = c.mom / c.rho;
        Primitive {
            rho: c.rho,
            u,
            p: ((self.consts.g8) * (c.energy - half((c.mom) * (u)))),
        }
    }

    /// `max_i (|u_i| + a_i)`.
    #[must_use]
    pub fn max_wave_speed(&self) -> Fix128 {
        self.cells.iter().fold(Fix128::ZERO, |m, c| {
            let w = self.prim(c);
            max(m, w.u.abs() + self.consts.sound(&w))
        })
    }

    /// `Δt = C_cfl Δx / max_i(|u_i| + a_i)`.
    ///
    /// # Errors
    ///
    /// [`EulerError::NonPositiveTimeStep`] when the result is not positive.
    pub fn cfl_time_step(&self) -> Result<Fix128, EulerError> {
        let dt = ((self.config.cfl) * (self.dx)) / self.max_wave_speed();
        if dt <= Fix128::ZERO {
            return Err(EulerError::NonPositiveTimeStep);
        }
        Ok(dt)
    }

    /// One step with the CFL time step; returns `Δt`.
    ///
    /// # Errors
    ///
    /// As [`Self::step_with_dt`]; the state is unchanged on error.
    pub fn step(&mut self) -> Result<Fix128, EulerError> {
        let dt = self.cfl_time_step()?;
        self.step_with_dt(dt)?;
        Ok(dt)
    }

    /// One step with a caller-chosen `Δt` (not checked against the CFL
    /// condition).
    ///
    /// # Errors
    ///
    /// [`EulerError::NonPositiveTimeStep`]; [`EulerError::VacuumGenerated`] /
    /// [`EulerError::RiemannNotConverged`] from the exact solver;
    /// [`EulerError::NonPositiveDensity`] / [`EulerError::NonPositivePressure`]
    /// for a stage that would leave an invalid cell. The state is unchanged
    /// on error.
    pub fn step_with_dt(&mut self, dt: Fix128) -> Result<(), EulerError> {
        if dt <= Fix128::ZERO {
            return Err(EulerError::NonPositiveTimeStep);
        }
        let lambda = dt / self.dx;
        let g0 = self.scaled_fluxes(&self.cells, lambda)?;
        let new = match self.config.time {
            TimeIntegrator::ForwardEuler => self.apply(&self.cells, &g0)?,
            TimeIntegrator::SspRk2 => {
                let u1 = self.apply(&self.cells, &g0)?;
                let g1 = self.scaled_fluxes(&u1, lambda)?;
                let h: Vec<Conserved> = g0
                    .iter()
                    .zip(g1.iter())
                    .map(|(a, b)| a.add(*b).halved())
                    .collect();
                self.apply(&self.cells, &h)?
            }
        };
        self.cells = new;
        self.time = self.time + dt;
        Ok(())
    }

    /// Steps with the CFL time step until `t_end` (the last step is shortened
    /// to land on `t_end` exactly); returns the number of steps. A `t_end`
    /// not after the current time does nothing.
    ///
    /// # Errors
    ///
    /// As [`Self::step_with_dt`]; steps already taken are kept.
    pub fn advance_to(&mut self, t_end: Fix128) -> Result<usize, EulerError> {
        let mut steps = 0;
        while self.time < t_end {
            let dt = min(self.cfl_time_step()?, t_end - self.time);
            self.step_with_dt(dt)?;
            steps += 1;
        }
        Ok(steps)
    }

    /// `U_i − (G_{i+½} − G_{i−½})` for every cell, validated.
    fn apply(&self, u: &[Conserved], g: &[Conserved]) -> Result<Vec<Conserved>, EulerError> {
        let mut out = Vec::with_capacity(u.len());
        for (i, c) in u.iter().enumerate() {
            let n = c.sub(g[i + 1].sub(g[i]));
            to_primitive_at(self.config.gamma, &n, i)?;
            out.push(n);
        }
        Ok(out)
    }

    /// Primitive cell values with two ghost cells on each side.
    pub(crate) fn extended<A: Arith>(&self, u: &[Conserved]) -> Vec<Flow<A>> {
        let n = u.len();
        let less_one = A::of(self.consts.g8);
        let mut ext = Vec::with_capacity(n + 4);
        let cell = |i: usize| Flow::of_cell(less_one, &u[i]);
        for j in (1..=2usize).rev() {
            ext.push(match self.config.left {
                Boundary::Transmissive => cell(0),
                Boundary::ReflectiveWall => cell((j - 1).min(n - 1)).mirrored(),
                Boundary::Periodic => cell((n - j % n) % n),
            });
        }
        ext.extend((0..n).map(cell));
        for j in 1..=2usize {
            ext.push(match self.config.right {
                Boundary::Transmissive => cell(n - 1),
                Boundary::ReflectiveWall => cell(n - 1 - (j - 1).min(n - 1)).mirrored(),
                Boundary::Periodic => cell((j - 1) % n),
            });
        }
        ext
    }

    /// What `face` makes of the states left and right of the `N + 1` interfaces
    /// `i = 0..=N`, from left to right, up to the first one it refuses.
    pub(crate) fn faces<A: Arith, E>(
        &self,
        reconstruction: Reconstruction,
        u: &[Conserved],
        face: impl Fn(&Flow<A>, &Flow<A>) -> Result<Conserved, E>,
    ) -> Result<Vec<Conserved>, E> {
        let ext = self.extended::<A>(u);
        let n = u.len();
        // slopes of ext[1..=n+2] (cells −1..=N)
        let slopes: Vec<Flow<A>> = match reconstruction {
            Reconstruction::FirstOrder => Vec::new(),
            Reconstruction::Muscl(lim) => (1..=n + 2)
                .map(|k| {
                    let (a, b, c) = (ext[k - 1], ext[k], ext[k + 1]);
                    Flow {
                        rho: limit(lim, b.rho - a.rho, c.rho - b.rho),
                        u: limit(lim, b.u - a.u, c.u - b.u),
                        p: limit(lim, b.p - a.p, c.p - b.p),
                    }
                })
                .collect(),
        };
        let mut g = Vec::with_capacity(n + 1);
        for i in 0..=n {
            // interface between ext[i + 1] (cell i−1) and ext[i + 2] (cell i)
            let (wl, wr) = if slopes.is_empty() {
                (ext[i + 1], ext[i + 2])
            } else {
                let (a, sa) = (ext[i + 1], slopes[i]);
                let (b, sb) = (ext[i + 2], slopes[i + 1]);
                (
                    Flow {
                        rho: a.rho + sa.rho.halved(),
                        u: a.u + sa.u.halved(),
                        p: a.p + sa.p.halved(),
                    },
                    Flow {
                        rho: b.rho - sb.rho.halved(),
                        u: b.u - sb.u.halved(),
                        p: b.p - sb.p.halved(),
                    },
                )
            };
            g.push(face(&wl, &wr)?);
        }
        Ok(g)
    }

    /// `(Δt/Δx) F_{i−½}` for the `N + 1` interfaces `i = 0..=N`.
    fn scaled_fluxes(&self, u: &[Conserved], lambda: Fix128) -> Result<Vec<Conserved>, EulerError> {
        self.faces(self.config.reconstruction, u, |l: &Flow<Fix128>, r| {
            let state = |w: &Flow<Fix128>| Primitive {
                rho: w.rho,
                u: w.u,
                p: w.p,
            };
            let f = interface_flux(self.config.solver, &self.consts, &state(l), &state(r))?;
            Ok(f.scale(lambda))
        })
    }

    /// Put `cells` in place of the present ones, `dt` later. The caller has checked them.
    pub(crate) fn replace(&mut self, cells: Vec<Conserved>, time: Fix128) {
        self.cells = cells;
        self.time = time;
    }
}

// ============================================================================
// World participant
// ============================================================================

/// Snapshot tag of [`EulerFv1dParticipant`]: the ASCII code `EUFV`, big endian.
pub const EULER_FV_PARTICIPANT_KIND: ParticipantKind =
    ParticipantKind::new(u32::from_be_bytes(*b"EUFV"));

/// Observation channel of [`EulerFv1dParticipant`]: the solver clock (world
/// seconds).
pub const EULER_FV_OBS_TIME: u32 = 0;

/// Observation channel of [`EulerFv1dParticipant`]: CFL steps taken in the
/// last substep it ran (the subcycle count).
pub const EULER_FV_OBS_LAST_STEPS: u32 = 1;

/// Observation channel of [`EulerFv1dParticipant`]: CFL steps taken since it
/// was built.
pub const EULER_FV_OBS_STEPS: u32 = 2;

/// Observation channels of [`EulerFv1dParticipant`]: the totals `Σρ`, `Σρu`,
/// `ΣE` ([`EulerFv1d::totals`]) after the last substep it ran.
pub const EULER_FV_OBS_MASS: u32 = 3;
/// See [`EULER_FV_OBS_MASS`].
pub const EULER_FV_OBS_MOMENTUM: u32 = 4;
/// See [`EULER_FV_OBS_MASS`].
pub const EULER_FV_OBS_ENERGY: u32 = 5;

/// Payload layout version written by [`EulerFv1dParticipant`].
const EULER_FV_PARTICIPANT_STATE_VERSION: u32 = 1;

/// Bytes before the cells: version, digest, clock, last step count, total
/// step count.
const EULER_FV_PARTICIPANT_HEADER: usize = 4 + 8 + 16 + 8 + 8;

/// Bytes of one cell (`ρ`, `ρu`, `E`).
const EULER_FV_CELL_BYTES: usize = 3 * 16;

/// A 1-D Euler finite-volume solver ([`EulerFv1d`]) that advances inside the
/// world's substep loop, splitting each substep into its own CFL steps
/// ([`StepRule::Subcycle`]).
///
/// # MODEL
///
/// - **Equations**: the 1-D compressible Euler equations
///   `∂U/∂t + ∂F(U)/∂x = 0`, `U = (ρ, ρu, E)`, ideal gas `p = (γ−1)(E − ρu²/2)`,
///   exactly as [`EulerFv1d::step_with_dt`] discretises them (Godunov or
///   MUSCL, exact or HLLC Riemann solver, the configured boundaries).
/// - **Units**: the solver's own (`Δx` and time in the world's length and
///   time units; the world's seconds drive the clock directly).
/// - **Scheduling**: [`Participant::step_rule`] is `StepRule::Subcycle`. Each
///   world substep of width `h` calls [`EulerFv1d::advance_to`]`(t + h)`: CFL
///   steps `Δt = C·Δx / s_max` from the current state, the last one shortened
///   to land on `t + h` exactly. The number of steps is a function of the
///   state alone, so the same state and substep give the same count — also
///   after a snapshot is restored.
/// - **Coupling**: none. The gas does not read or push the world's bodies and
///   declares no ports.
/// - **Conservation and range**: as [`EulerFv1d`] — under periodic boundaries
///   the totals `Σρ`, `Σρu`, `ΣE` are kept bit for bit (the interface fluxes
///   cancel exactly in [`Fix128`]); a state the solver refuses (non-positive
///   density or pressure, a step that cannot be represented) makes the substep
///   fail with [`ParticipantFault::OutOfRange`] and leaves the participant as
///   it was.
/// - **Verification**: `tests/analytic_euler_fv_participant.rs` — the Sod
///   shock tube through the world against the exact Riemann solution
///   ([`exact_riemann`], checked against Toro's table 4.2 in
///   `tests/analytic_euler_fv.rs`), with the density L1 error converging under
///   refinement; world path equal to direct `advance_to` calls bit for bit;
///   periodic totals kept bit for bit through the world; the subcycle count
///   the same after snapshot and resume; foreign payloads refused.
///
/// # Determinism
///
/// All arithmetic is [`Fix128`] inside [`EulerFv1d`]; the participant adds one
/// clock target per substep and integer step counts.
///
/// # Snapshot payload
///
/// Little endian: `version: u32` (1), `digest: u64`, the solver clock as a
/// [`Fix128`] (`hi: i64`, `lo: u64`), the last subcycle count (`u64`), the
/// total step count (`u64`), then each cell's `ρ`, `ρu`, `E` as [`Fix128`].
/// The digest is FNV-1a 64 over the configuration, `Δx` and the cell count;
/// [`Participant::check_state`] refuses a payload of another length
/// ([`StateError::Length`]), version or digest, or one whose cells the solver
/// would not accept (non-positive density or pressure) or whose clock is
/// negative ([`StateError::InvalidValue`]).
#[derive(Clone, Debug)]
pub struct EulerFv1dParticipant {
    solver: EulerFv1d,
    digest: u64,
    last_steps: u64,
    steps: u64,
}

impl EulerFv1dParticipant {
    /// The participant for `solver`, keeping its clock.
    #[must_use]
    pub fn new(solver: EulerFv1d) -> Self {
        let digest = euler_participant_digest(&solver);
        Self {
            solver,
            digest,
            last_steps: 0,
            steps: 0,
        }
    }

    /// The solver it advances.
    #[must_use]
    pub fn solver(&self) -> &EulerFv1d {
        &self.solver
    }

    /// CFL steps taken in the last substep it ran.
    #[must_use]
    pub fn last_steps(&self) -> u64 {
        self.last_steps
    }

    /// CFL steps taken since it was built.
    #[must_use]
    pub fn steps(&self) -> u64 {
        self.steps
    }

    fn state_len(&self) -> usize {
        EULER_FV_PARTICIPANT_HEADER + self.solver.cells.len() * EULER_FV_CELL_BYTES
    }
}

fn euler_participant_digest(s: &EulerFv1d) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    let mut eat = |bytes: &[u8]| {
        for &b in bytes {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
    };
    let c = &s.config;
    let tag = |b: Boundary| match b {
        Boundary::Transmissive => 0u8,
        Boundary::ReflectiveWall => 1,
        Boundary::Periodic => 2,
    };
    eat(&[
        match c.solver {
            RiemannSolver::Exact => 0,
            RiemannSolver::Hllc => 1,
        },
        match c.reconstruction {
            Reconstruction::FirstOrder => 0,
            Reconstruction::Muscl(Limiter::Minmod) => 1,
            Reconstruction::Muscl(Limiter::VanLeer) => 2,
        },
        match c.time {
            TimeIntegrator::ForwardEuler => 0,
            TimeIntegrator::SspRk2 => 1,
        },
        tag(c.left),
        tag(c.right),
    ]);
    for f in [c.gamma, c.cfl, s.dx] {
        eat(&f.hi.to_le_bytes());
        eat(&f.lo.to_le_bytes());
    }
    eat(&(s.cells.len() as u64).to_le_bytes());
    h
}

fn euler_u64_at(bytes: &[u8], at: usize) -> u64 {
    let mut b = [0u8; 8];
    b.copy_from_slice(&bytes[at..at + 8]);
    u64::from_le_bytes(b)
}

fn euler_fix_at(bytes: &[u8], at: usize) -> Fix128 {
    Fix128 {
        hi: euler_u64_at(bytes, at) as i64,
        lo: euler_u64_at(bytes, at + 8),
    }
}

fn euler_put_fix(out: &mut Vec<u8>, f: Fix128) {
    out.extend_from_slice(&f.hi.to_le_bytes());
    out.extend_from_slice(&f.lo.to_le_bytes());
}

impl Participant for EulerFv1dParticipant {
    fn kind(&self) -> ParticipantKind {
        EULER_FV_PARTICIPANT_KIND
    }

    fn step_rule(&self) -> StepRule {
        StepRule::Subcycle
    }

    fn substep(&mut self, _ctx: &mut SubstepCtx<'_>, h: Fix128) -> Result<(), ParticipantFault> {
        // Advance a copy: an error part way leaves this participant untouched.
        let target = self
            .solver
            .time
            .checked_add(h)
            .ok_or(ParticipantFault::OutOfRange)?;
        let mut next = self.solver.clone();
        let n = next
            .advance_to(target)
            .map_err(|_| ParticipantFault::OutOfRange)? as u64;
        let steps = self
            .steps
            .checked_add(n)
            .ok_or(ParticipantFault::OutOfRange)?;
        self.solver = next;
        self.last_steps = n;
        self.steps = steps;
        Ok(())
    }

    fn observe(&self, out: &mut ObservationSink) {
        let t = self.solver.totals();
        out.push(EULER_FV_OBS_TIME, self.solver.time);
        out.push(
            EULER_FV_OBS_LAST_STEPS,
            Fix128::from_int(self.last_steps as i64),
        );
        out.push(EULER_FV_OBS_STEPS, Fix128::from_int(self.steps as i64));
        out.push(EULER_FV_OBS_MASS, t.rho);
        out.push(EULER_FV_OBS_MOMENTUM, t.mom);
        out.push(EULER_FV_OBS_ENERGY, t.energy);
    }

    fn write_state(&self, out: &mut Vec<u8>) {
        out.extend_from_slice(&EULER_FV_PARTICIPANT_STATE_VERSION.to_le_bytes());
        out.extend_from_slice(&self.digest.to_le_bytes());
        euler_put_fix(out, self.solver.time);
        out.extend_from_slice(&self.last_steps.to_le_bytes());
        out.extend_from_slice(&self.steps.to_le_bytes());
        for c in &self.solver.cells {
            euler_put_fix(out, c.rho);
            euler_put_fix(out, c.mom);
            euler_put_fix(out, c.energy);
        }
    }

    fn check_state(&self, bytes: &[u8]) -> Result<(), StateError> {
        let expected = self.state_len();
        if bytes.len() != expected {
            return Err(StateError::Length {
                expected,
                found: bytes.len(),
            });
        }
        let mut version = [0u8; 4];
        version.copy_from_slice(&bytes[0..4]);
        if u32::from_le_bytes(version) != EULER_FV_PARTICIPANT_STATE_VERSION
            || euler_u64_at(bytes, 4) != self.digest
            || euler_fix_at(bytes, 12) < Fix128::ZERO
        {
            return Err(StateError::InvalidValue);
        }
        for (i, cell) in bytes[EULER_FV_PARTICIPANT_HEADER..]
            .chunks_exact(EULER_FV_CELL_BYTES)
            .enumerate()
        {
            let c = Conserved {
                rho: euler_fix_at(cell, 0),
                mom: euler_fix_at(cell, 16),
                energy: euler_fix_at(cell, 32),
            };
            to_primitive_at(self.solver.config.gamma, &c, i)
                .map_err(|_| StateError::InvalidValue)?;
        }
        Ok(())
    }

    fn read_state(&mut self, bytes: &[u8]) {
        self.solver.time = euler_fix_at(bytes, 12);
        self.last_steps = euler_u64_at(bytes, 28);
        self.steps = euler_u64_at(bytes, 36);
        self.solver.cells = bytes[EULER_FV_PARTICIPANT_HEADER..]
            .chunks_exact(EULER_FV_CELL_BYTES)
            .map(|cell| Conserved {
                rho: euler_fix_at(cell, 0),
                mom: euler_fix_at(cell, 16),
                energy: euler_fix_at(cell, 32),
            })
            .collect();
    }
}

// The participant's oracles compile as lib tests too, so the participant's lines count in the
// `--lib` coverage (the same file runs as the integration test `analytic_euler_fv_participant`).
#[cfg(test)]
#[path = "../tests/analytic_euler_fv_participant.rs"]
mod analytic_euler_fv_participant_oracle;

#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(not(feature = "std"))]
    use alloc::string::ToString;

    #[test]
    #[allow(
        clippy::disallowed_methods,
        reason = "independent reference: platform f64 ln and exp compared to the Fix128 ln / exp helpers at representable inputs"
    )]
    fn ln_and_exp_are_accurate() {
        for &x in &[1e-9, 0.001_89, 0.3, 1.0, 1.7, 7.0, 4600.0] {
            // reference at the representable input (1e-9 itself is 2⁻⁶⁴-truncated)
            let xf = Fix128::from_f64(x);
            let l = ln_pos(xf).to_f64();
            assert!((l - xf.to_f64().ln()).abs() < 1e-15, "ln {x}: {l}");
        }
        for &x in &[-30.0, -3.3, -0.2, 0.0, 0.5, 2.0, 20.0] {
            // relative 1e-15, or the 2⁻⁶⁴ resolution for small results
            let e = exp_fix(Fix128::from_f64(x)).to_f64();
            let r = Fix128::from_f64(x).to_f64().exp();
            assert!((e - r).abs() < 1e-15 * r + 1e-19, "exp {x}: {e}");
        }
    }

    #[test]
    fn pow_pos_of_a_positive_base_is_rounded_once() {
        // oracle: 2^62.5 = √2 · 2^62, raw √2 · 2^126 = round(isqrt(2^253)) (exact
        // integer). The bound is the documented one, relative 2·2⁻⁶⁴; taking
        // ln 2 rounded to 64 bits first, then e^(62.5·ln 2), is off by 13·2⁻⁶⁴
        let got = pow_pos(Fix128::from_int(2), Fix128::from_ratio(125, 2));
        let want: i128 = 120_307_984_584_002_255_772_516_886_238_812_528_464;
        let raw = (i128::from(got.hi) << 64) | i128::from(got.lo);
        let bound = 1 + 2 * (want >> 64) as u128;
        assert!(
            raw.abs_diff(want) <= bound,
            "2^62.5: got {raw}, want {want}"
        );
    }

    #[test]
    fn pow_pos_reads_a_non_positive_base_as_the_smallest_positive_value() {
        // ln_pos(x ≤ 0) = ln 2⁻⁶⁴, so x^½ = 2⁻³², raw 2^32 (within the one
        // ulp of exp below 1), for zero and for a negative base
        for x in [Fix128::ZERO, Fix128::from_int(-3)] {
            let got = pow_pos(x, Fix128::from_ratio(1, 2));
            let raw = (i128::from(got.hi) << 64) | i128::from(got.lo);
            assert!(raw.abs_diff(1 << 32) <= 1, "{x:?}^0.5: got {raw}");
        }
    }

    #[test]
    fn symmetric_helpers() {
        let a = Fix128::from_ratio(1, 3);
        let b = Fix128::from_ratio(1, 7);
        assert_eq!(((-a) * (b)), -((a) * (b)));
        assert_eq!(half(-a), -half(a));
    }

    fn two() -> Fix128 {
        Fix128::from_int(2)
    }

    fn state(rho: i64, u: Fix128, p: i64) -> Primitive {
        Primitive {
            rho: Fix128::from_int(rho),
            u,
            p: Fix128::from_int(p),
        }
    }

    fn near(a: Fix128, b: Fix128, tol: f64) -> bool {
        (a - b).abs().to_f64() < tol
    }

    /// oracle: every error prints the message its documentation gives.
    #[test]
    fn error_messages() {
        for (e, text) in [
            (EulerError::NoCells, "euler_fv: no cells"),
            (EulerError::GammaNotAboveOne, "euler_fv: gamma must be > 1"),
            (
                EulerError::CflOutOfRange,
                "euler_fv: CFL number must be in (0, 1]",
            ),
            (
                EulerError::NonPositiveSpacing,
                "euler_fv: cell width must be > 0",
            ),
            (
                EulerError::NonPositiveTimeStep,
                "euler_fv: time step must be > 0",
            ),
            (
                EulerError::PeriodicMismatch,
                "euler_fv: periodic boundary must be used on both ends",
            ),
            (
                EulerError::NonPositiveDensity { cell: 4 },
                "euler_fv: non-positive density in cell 4",
            ),
            (
                EulerError::NonPositivePressure { cell: 4 },
                "euler_fv: non-positive pressure in cell 4",
            ),
            (
                EulerError::VacuumGenerated,
                "euler_fv: Riemann problem generates vacuum",
            ),
            (
                EulerError::RiemannNotConverged,
                "euler_fv: star-pressure iteration did not converge",
            ),
        ] {
            assert_eq!(e.to_string(), text);
        }
    }

    /// oracle: for `γ = 2` the state `ρ = 1, u = 2, p = 3` has momentum 2 and
    /// energy `p/(γ − 1) + ρu²/2 = 3 + 2 = 5`, and flux
    /// `(ρu, ρu² + p, u(E + p)) = (2, 7, 16)`; the conversion back gives the
    /// state again. A non-positive density or pressure is refused.
    #[test]
    fn conserved_primitive_and_flux_closed_form() {
        let w = state(1, two(), 3);
        let c = Conserved::from_primitive(two(), &w);
        let want = Conserved {
            rho: Fix128::ONE,
            mom: two(),
            energy: Fix128::from_int(5),
        };
        assert_eq!(c, want);
        assert_eq!(c.to_primitive(two()), Ok(w));
        assert_eq!(
            physical_flux(two(), &w),
            Conserved {
                rho: two(),
                mom: Fix128::from_int(7),
                energy: Fix128::from_int(16)
            }
        );
        let empty = Conserved::default();
        assert_eq!(
            empty.to_primitive(two()),
            Err(EulerError::NonPositiveDensity { cell: 0 })
        );
        let cold = Conserved {
            energy: Fix128::from_int(2),
            ..want
        };
        assert_eq!(
            cold.to_primitive(two()),
            Err(EulerError::NonPositivePressure { cell: 0 })
        );
    }

    /// oracle: minmod picks the smaller slope of equal sign and 0 across a
    /// sign change; van Leer gives `2ab/(a + b)` (`2·3/4 = 3/2` for 1 and 3)
    /// and 0 across a sign change.
    #[test]
    fn limiters_closed_form() {
        let (one, three) = (Fix128::ONE, Fix128::from_int(3));
        assert_eq!(limit(Limiter::Minmod, one, three), one);
        assert_eq!(limit(Limiter::Minmod, -one, -three), -one);
        assert_eq!(limit(Limiter::Minmod, one, -three), Fix128::ZERO);
        assert_eq!(
            limit(Limiter::VanLeer, one, three),
            Fix128::from_ratio(3, 2)
        );
        assert_eq!(limit(Limiter::VanLeer, one, -three), Fix128::ZERO);
    }

    /// oracle: a Riemann problem between equal states has the star state of
    /// that state (`p* = 3`, `u* = 1/2`) and samples to it; the Godunov and
    /// HLLC fluxes are then the physical flux. Two states flying apart with
    /// `u_R − u_L = 200 ≥ 2(a_L + a_R)/(γ − 1)` open a vacuum (6 does not); a supersonic
    /// pair (`u = ±10`, `a = √6`) takes the upwind physical flux exactly.
    #[test]
    fn riemann_problems_closed_form() {
        let w = state(1, Fix128::from_ratio(1, 2), 3);
        let star = exact_riemann(two(), &w, &w).expect("converges");
        assert!(near(star.p, Fix128::from_int(3), 1e-12), "{star:?}");
        assert!(near(star.u, Fix128::from_ratio(1, 2), 1e-12), "{star:?}");
        for s in [-Fix128::from_int(5), Fix128::ZERO, Fix128::from_int(5)] {
            let got = star.sample(two(), &w, &w, s);
            assert!(
                near(got.rho, w.rho, 1e-12) && near(got.u, w.u, 1e-12) && near(got.p, w.p, 1e-12)
            );
        }
        let f = physical_flux(two(), &w);
        for solver in [RiemannSolver::Exact, RiemannSolver::Hllc] {
            let g = numerical_flux(solver, two(), &w, &w).expect("flux");
            assert!(
                near(g.rho, f.rho, 1e-12)
                    && near(g.mom, f.mom, 1e-12)
                    && near(g.energy, f.energy, 1e-12),
                "{solver:?}"
            );
        }
        let apart = (
            state(1, -Fix128::from_int(100), 3),
            state(1, Fix128::from_int(100), 3),
        );
        assert_eq!(
            exact_riemann(two(), &apart.0, &apart.1),
            Err(EulerError::VacuumGenerated)
        );
        // `u_R − u_L = 6 < 2(a_L + a_R) = 4√6 ≈ 9.8`: a star state, no vacuum
        let near_apart = (
            state(1, -Fix128::from_int(3), 3),
            state(1, Fix128::from_int(3), 3),
        );
        assert!(exact_riemann(two(), &near_apart.0, &near_apart.1).is_ok());
        let left = state(2, Fix128::from_int(-10), 3);
        let fast = state(1, Fix128::from_int(10), 3);
        assert_eq!(
            numerical_flux(
                RiemannSolver::Hllc,
                two(),
                &fast,
                &state(2, Fix128::from_int(10), 3)
            ),
            Ok(physical_flux(two(), &fast))
        );
        assert_eq!(
            numerical_flux(
                RiemannSolver::Hllc,
                two(),
                &state(2, Fix128::from_int(-10), 3),
                &left
            ),
            Ok(physical_flux(two(), &left))
        );
    }

    /// oracle: the solver refuses `γ ≤ 1`, a CFL outside `(0, 1]`, a periodic
    /// boundary on one end only, no cells, a non-positive width, a bad cell
    /// (with its index) and a non-positive step.
    #[test]
    fn solver_refusals() {
        let w = [state(1, Fix128::ZERO, 1)];
        let dx = Fix128::ONE;
        let cfg = EulerConfig::godunov(two());
        let new =
            |c: EulerConfig, dx: Fix128, cells: &[Primitive]| EulerFv1d::new(c, dx, cells).err();
        assert_eq!(
            new(EulerConfig::godunov(Fix128::ONE), dx, &w),
            Some(EulerError::GammaNotAboveOne)
        );
        assert_eq!(
            new(
                EulerConfig {
                    cfl: Fix128::ZERO,
                    ..cfg
                },
                dx,
                &w
            ),
            Some(EulerError::CflOutOfRange)
        );
        assert_eq!(
            new(EulerConfig { cfl: two(), ..cfg }, dx, &w),
            Some(EulerError::CflOutOfRange)
        );
        assert_eq!(
            new(
                EulerConfig {
                    left: Boundary::Periodic,
                    ..cfg
                },
                dx,
                &w
            ),
            Some(EulerError::PeriodicMismatch)
        );
        assert_eq!(new(cfg, dx, &[]), Some(EulerError::NoCells));
        assert_eq!(
            new(cfg, Fix128::ZERO, &w),
            Some(EulerError::NonPositiveSpacing)
        );
        assert_eq!(
            new(cfg, dx, &[w[0], state(0, Fix128::ZERO, 1)]),
            Some(EulerError::NonPositiveDensity { cell: 1 })
        );
        assert_eq!(
            new(cfg, dx, &[w[0], w[0], state(1, Fix128::ZERO, 0)]),
            Some(EulerError::NonPositivePressure { cell: 2 })
        );
        let mut s = EulerFv1d::new(cfg, dx, &w).expect("valid");
        assert_eq!(
            s.step_with_dt(Fix128::ZERO),
            Err(EulerError::NonPositiveTimeStep)
        );
    }

    /// oracle: a uniform state is a steady solution for every scheme and
    /// boundary (identical interface fluxes cancel): the cells stay exactly
    /// as given while time advances by the CFL step
    /// `cfl·dx/(|u| + √(γp/ρ))`. Walls need `u = 0`. `advance_to` stops
    /// exactly at the end time. Totals are 8 times the cell.
    #[test]
    fn uniform_state_is_steady_for_every_scheme() {
        let moving = Fix128::from_ratio(1, 2);
        let cases = [
            (EulerConfig::godunov(two()), moving),
            (
                EulerConfig::muscl(two(), RiemannSolver::Hllc, Limiter::Minmod),
                moving,
            ),
            (
                EulerConfig::muscl(two(), RiemannSolver::Exact, Limiter::VanLeer),
                moving,
            ),
            (
                EulerConfig {
                    left: Boundary::Periodic,
                    right: Boundary::Periodic,
                    ..EulerConfig::muscl(two(), RiemannSolver::Hllc, Limiter::VanLeer)
                },
                moving,
            ),
            (
                EulerConfig {
                    left: Boundary::ReflectiveWall,
                    right: Boundary::ReflectiveWall,
                    ..EulerConfig::godunov(two())
                },
                Fix128::ZERO,
            ),
            (
                EulerConfig {
                    left: Boundary::ReflectiveWall,
                    right: Boundary::ReflectiveWall,
                    ..EulerConfig::muscl(two(), RiemannSolver::Exact, Limiter::Minmod)
                },
                Fix128::ZERO,
            ),
        ];
        for (cfg, u) in cases {
            let w = state(1, u, 3);
            let dx = Fix128::from_ratio(1, 8);
            let mut s = EulerFv1d::new(cfg, dx, &[w; 8]).expect("valid");
            assert_eq!(*s.config(), cfg);
            assert_eq!(s.dx(), dx);
            let cell = Conserved::from_primitive(two(), &w);
            assert_eq!(s.totals(), cell.scale(Fix128::from_int(8)));
            let speed = u.to_f64() + 6f64.sqrt();
            assert!(
                (s.max_wave_speed().to_f64() - speed).abs() < 1e-12,
                "{cfg:?}"
            );
            let dt = s.step().expect("step");
            assert!(
                (dt.to_f64() - cfg.cfl.to_f64() / 8.0 / speed).abs() < 1e-12,
                "{cfg:?}"
            );
            assert_eq!(s.time(), dt);
            assert!(s.cells().iter().all(|c| *c == cell), "{cfg:?}");
            let t_end = Fix128::from_ratio(1, 4);
            let steps = s.advance_to(t_end).expect("advance");
            assert!(steps >= 1);
            assert_eq!(s.time(), t_end);
            assert!(s.cells().iter().all(|c| *c == cell), "{cfg:?}");
            assert!(s
                .primitives()
                .iter()
                .all(|p| near(p.p, w.p, 1e-12) && p.u == w.u));
        }
    }
}
