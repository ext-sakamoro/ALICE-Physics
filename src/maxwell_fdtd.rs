//! Maxwell field solver on a Yee (FDTD) lattice, in normalised units.
//!
//! This is the field solver that [`crate::electromagnetic`] is not:
//! that module applies `F = q(E + v×B)` to a rigid body from a *prescribed*
//! analytic source, and says so in its own header. Here the field itself is a
//! state variable that is marched in time by the curl equations.
//!
//! # Units — normalised, not SI (this is forced, not a preference)
//!
//! `c = ε₀ = μ₀ = 1` and `Δx = Δy = Δz = 1`, so a time step is the Courant
//! number `S = c·Δt/Δx` and nothing else. Lengths are counted in cells and
//! frequencies come out in units of `c/Δx`.
//!
// LIMITATION(COV-EM-004): SI units cannot be used here.
//! ⚠️ **SI units cannot be used here.** [`Fix128`] is Q64.64, so its resolution
//! is the *absolute* constant `2⁻⁶⁴ ≈ 5.421e-20` — there is no exponent. The
//! individual constants survive (`ε₀ = 8.854e-12` keeps 28 significant bits,
//! `μ₀` keeps 45), but their **product does not**: `ε₀·μ₀` is `1/c² ≈
//! 1.113e-17`, which is only 205 ULP, so it retains **8 significant bits** and
//! lands 1.2e-3 away from the true value; a light speed recovered from it as
//! `1/√(ε₀μ₀)` is off by 6.0e-4 (measured 2026-09-29). The failure also scales
//! with the cell size a caller picks — an SI Courant consistency check
//! (`Δt/(ε₀Δx) · Δt/(μ₀Δx)` against `S²`) drifts from 3.4e-9 at `Δx = 1 m` to
//! 2.0e-3 at `Δx = 1 µm` — so it is not something an API can guard against.
//!
//! Callers that want SI convert at the boundary: multiply lengths by `Δx`,
//! times by `Δx/c`, and scale `E`/`H` by the wave impedance `Z₀`.
//!
//! # Lattice
//!
//! Standard Yee staggering on an `nx × ny × nz` cell block. `E` lives on cell
//! edges and `H` on cell faces, which is what makes the discrete `∇·(∇×·)`
//! telescope:
//!
//! ```text
//! Ex at (i+½, j,   k  )   nx   × ny+1 × nz+1
//! Ey at (i,   j+½, k  )   nx+1 × ny   × nz+1
//! Ez at (i,   j,   k+½)   nx+1 × ny+1 × nz
//! Hx at (i,   j+½, k+½)   nx+1 × ny   × nz
//! Hy at (i+½, j,   k+½)   nx   × ny+1 × nz
//! Hz at (i+½, j+½, k  )   nx   × ny   × nz+1
//! ```
//!
//! This is the same staggering idea as [`crate::eulerian_grid::MacGrid`]
//! (face-centred vectors, centre-centred scalar) and shares its index
//! arithmetic; the difference is which components sit on edges versus faces.
//!
//! # Boundary
//!
//! Perfect electric conductor (PEC) on all six walls: the tangential `E` on a
//! wall is held at zero and is never written. A PEC box is a closed resonant
//! cavity, which is what gives the closed-form oracle its modes.
//!
//! [`Absorber::GradedPml`] lines the walls with a Bérenger split-field PML,
//! still PEC-backed, so an outgoing wave is attenuated on the way in and again
//! on the way back out. ⚠️ The split update runs **only** on samples whose
//! conductivity is non-zero on one of their two loss axes; everywhere else the
//! loss-free update runs unchanged, which is what keeps a lattice without an
//! absorber bit-identical. `Fix128` multiplication rounds to the nearest
//! `2⁻⁶⁴`, so `S·a + S·b` and `S·(a + b)` differ by 1 ULP in 37.6% of random
//! pairs at `S = 1/2` and in 25.3% at `S = 9/16` (200000 pairs each) — splitting
//! the interior too would have broken every exact cavity oracle.
//!
//! # Time stepping
//!
//! Leap-frog, `E` on integer steps and `H` on half steps:
//!
//! ```text
//! H^{n+½} = H^{n−½} − S · (∇×E)^n
//! E^{n+1} = E^{n}   + S · (∇×H)^{n+½}
//! ```
//!
//! Eliminating `H` gives `E^{n+1} = 2E^n − E^{n−1} − S²·(∇×∇×E)^n`, which is
//! the form the oracle exploits: the discrete curl-curl operator on a PEC box
//! is diagonalised exactly by the sine modes, so a projected amplitude obeys a
//! scalar three-term recurrence whose coefficient is a closed form.
//!
//! # Stability
//!
//! The 3-D Courant limit is `S ≤ 1/√3 = 0.577350269…`. [`COURANT_3D`] is
//! `9/16 = 0.5625`, the largest dyadic rational under that bound with a
//! denominator up to 2⁸ apart from `73/128` and `147/256`; a dyadic `S` keeps
//! the update coefficient exactly representable in Q64.64.
//!
//! # Determinism
//!
//! Every operation is [`Fix128`] add / sub / mul. No transcendental is reached
//! for, so nothing here can touch a platform `libm`. The lattice is swept in
//! index order, so two runs on different targets produce bit-identical fields.
//!
//! ⚠️ `Fix128` multiplication **rounds** (to the nearest, ties to even), so it
//! does not distribute over a sum: over the six terms of a divergence `(Σf)·S`
//! and `Σ(f·S)` differ by at most 3 ULP. The textbook claim that a Yee lattice
//! keeps `∇·B` at exactly zero is a statement about continuum arithmetic and
//! **does not survive the rounding** — see
//! [`YeeGrid::div_b`], whose contract is a small bounded residual, not zero.
//!
//! # Sources, Gauss's law and charge continuity
//!
//! A lattice starts source free and stays that way — and stays exactly as
//! cheap — until [`YeeGrid::set_current`] or [`YeeGrid::set_charge`] is called,
//! which is when the `J` and `ρ` storage is allocated. With sources present,
//! Ampère's law carries the conduction term:
//!
//! ```text
//! E^{n+1} = E^{n} + S · (∇×H)^{n+½} − S · J
//! ρ^{n+1} = ρ^{n} − S · (∇·J)
//! ```
//!
//! `J` sits on edges alongside `E`; `ρ` sits on the **interior nodes**, which
//! is where the node divergence `∇·E` has all six of the edges it needs. The
//! two Gauss laws are then:
//!
//! ```text
//! ∇·E = ρ     ([`YeeGrid::div_e`], [`YeeGrid::gauss_residual`])
//! ∇·B = 0     ([`YeeGrid::div_b`])
//! ```
//!
//! Neither is imposed. Both are **consequences** of the update, and that is
//! what makes them worth testing: `∇·(∇×H)` telescopes to zero on this lattice,
//! so `∇·E − ρ` changes by exactly `S·(∇·J) − S·(∇·J) = 0` per step. The
//! cancellation is what a test can pin, and it only happens if the same
//! discrete divergence is used on both sides — the charge-conserving-deposition
//! condition that particle-in-cell codes have to satisfy for the same reason.
//!
//! ⚠️ The cancellation is **bit-exact only when `S·J` is exactly representable**
//! (for instance dyadic `S` with integer `J`). Otherwise the `E` update
//! rounds six products and the `ρ` update rounds one product of their sum, and
//! those disagree by up to 3 ULP per step — the same rounding that keeps
//! `∇·B` off the zero bit pattern.
//!
//! # Materials
//!
//! [`YeeGrid::with_materials`] gives every **cell** an isotropic relative
//! permittivity `ε_r`, relative permeability `μ_r` and electric conductivity
//! `σ` ([`Material`], laid out by a [`MaterialMap`]). The update becomes the
//! one in Taflove & Hagness, *Computational Electrodynamics*, ch. 3:
//!
//! ```text
//! H ← H − (S/μ)·(∇×E)
//! E ← C_a·E + C_b·(∇×H − J)
//! a   = σ·S/(2ε)
//! C_a = (1 − a)/(1 + a)
//! C_b = (S/ε)/(1 + a)
//! ```
//!
//! A field sample does not sit inside one cell, so each sample reads an
//! average of the cells that touch it ([`YeeGrid::effective_material`]):
//!
//! - **`E` edges: arithmetic mean of `ε` and of `σ`** over the (up to) four
//!   cells around the edge. `E` on an edge is tangential to every cell face
//!   that meets there, and tangential `E` is continuous across an interface,
//!   so the cells act as capacitors (and conductances) **in parallel**, whose
//!   effective value is the area-weighted arithmetic mean.
//! - **`H` faces: harmonic mean of `μ`** over the (up to) two cells sharing the
//!   face. `H` on a face is normal to it, and the normal `B = μH` is what is
//!   continuous, so the two half cells act **in series** along the normal:
//!   `μ_eff = 2/(1/μ₁ + 1/μ₂)`.
//!
//! When every contributing cell carries the same value the sample takes that
//! value exactly rather than through the mean, so a uniform region has exact
//! coefficients and a vacuum sample is exactly `ε = μ = 1, σ = 0`.
//!
//! ⚠️ **A sample whose averaged material is vacuum runs the loss-free update
//! unchanged**, the same rule the absorber follows. For such a sample `C_a = 1`
//! and `C_b = S` exactly, so the general expression would give the same bits
//! anyway — but keeping the original expression on those samples is what makes
//! "a vacuum map is bit-identical to no map" a property of the code path rather
//! than of an arithmetic coincidence.
//!
//! Stability: the explicit update is stable when `3·S² ≤ ε_min·μ_min` over the
//! cells (the vacuum `S ≤ 1/√3` with the slowest-wave correction; every
//! averaged sample is at least the cell minimum, so this bound covers them).
// LIMITATION(COV-EM-003): Unlike [`YeeGrid::new`], [`YeeGrid::with_materials`] rejects a step that violates it.
//! Unlike [`YeeGrid::new`], [`YeeGrid::with_materials`] rejects a step that
//! violates it. A conductivity only damps (the semi-implicit `C_a` has modulus
//! below one), so it does not enter the bound.
//!
//! Gauss's law becomes `∇·(εE) = ρ` ([`YeeGrid::div_d`]); with `σ = 0` it is
//! carried by the update exactly as in vacuum, because `ε·C_b = S`. With
// LIMITATION(COV-EM-011): `σ > 0` the conduction current `σE` moves charge that `ρ` does not track
//! `σ > 0` the conduction current `σE` moves charge that `ρ` does not track,
//! so the residual relaxes rather than being conserved there.
//!
// LIMITATION(COV-EM-023): The absorber and the materials cannot both act on one sample: the split PML update has no material coefficients.
//! The absorber and the materials cannot both act on one sample: the split PML
//! update has no material coefficients. [`YeeGrid::with_materials`] returns
//! [`MaterialError::AbsorberOverlap`] when a sample is both absorbing and
//! non-vacuum, so a PML has to be lined with vacuum (and
//! [`Absorber::Uniform`], which makes every sample absorbing, admits only a
//! vacuum map — put the loss in [`Material::sigma`] instead).
//!
//! # Scope
//!
//! Isotropic, non-dispersive materials only: no tensors, no frequency-dependent
//! (Debye / Drude / Lorentz) media, no magnetic conductivity, and no
// LIMITATION(COV-EM-040): Interfaces are staircased to the cell grid (no conformal correction).
//! bidirectional coupling to the thermal or piezoelectric solvers. Interfaces
//! are staircased to the cell grid (no conformal correction).

use crate::math::Fix128;
use crate::world_participant::{
    ObservationSink, Participant, ParticipantFault, ParticipantKind, StateError, StepRule,
    SubstepCtx,
};
use core::fmt;

#[cfg(not(feature = "std"))]
use alloc::boxed::Box;
#[cfg(not(feature = "std"))]
use alloc::vec;
#[cfg(not(feature = "std"))]
use alloc::vec::Vec;

/// Courant number `9/16 = 0.5625`, the recommended step for a 3-D lattice.
///
/// Under the 3-D limit `1/√3 = 0.577350269…` with 2.6% of margin, and dyadic,
/// so `S` and `S²` are both exact in Q64.64. Raw value `9·2⁶⁰`.
pub const COURANT_3D: Fix128 = Fix128::from_raw(0, 10_376_293_541_461_622_784);

/// Which of the six staggered field components an index refers to.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Component {
    /// `Ex`, on edges along x.
    Ex,
    /// `Ey`, on edges along y.
    Ey,
    /// `Ez`, on edges along z.
    Ez,
    /// `Hx`, on faces normal to x.
    Hx,
    /// `Hy`, on faces normal to y.
    Hy,
    /// `Hz`, on faces normal to z.
    Hz,
}

/// What absorbs at the walls, chosen once at construction.
///
/// The variant decides whether a lattice allocates split-field storage at all;
/// [`Absorber::None`] allocates nothing and leaves [`YeeGrid::step`] on exactly
/// the arithmetic it performs without this type existing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Absorber {
    /// Nothing: all six walls are plain PEC and the lattice is a closed cavity.
    None,
    /// Bérenger split-field PML, `depth[axis]` cells thick on both walls of
    /// that axis.
    ///
    /// The conductivity is graded as `σ(u) = σ_max·(u/depth)³` with `u` the
    /// distance into the layer, which is the usual cubic profile; the grading
    /// is what keeps the layer from reflecting off its own front face.
    /// [`theoretical_pml_reflection`] gives the continuum round-trip
    /// reflection one axis's `(depth, sigma_max)` pair is aiming at.
    ///
    /// ⚠️ **Three depths rather than one, and this is a testability
    /// requirement — do not collapse it back to a scalar.** Each split half
    /// field is damped by the conductivity of *one named axis*. With a single
    /// depth all three axes carry the same profile, so swapping two of those
    /// names changes the arithmetic on no sample at all and the wiring becomes
    /// **unverifiable in principle**. A destruction test measured this on
    /// 2026-09-30: reading `Exy`'s coefficient from the `z` profile instead of
    /// the `y` profile left every oracle in `tests/analytic_maxwell_fdtd.rs`
    /// green, and it still did after the absorption measurement was moved to an
    /// anisotropic lattice — a field damped by the wrong axis is still a damped
    /// field, so every scalar measurement passes. What catches it is
    /// `relabelling_the_axes_relabels_the_solution_exactly`, and that oracle
    /// needs a configuration the cyclic permutation does **not** map to itself.
    /// Three depths are what make such a configuration expressible.
    ///
    /// Being able to line only two walls (a quasi-2-D run) is a convenience
    /// this happens to buy; it is not the reason.
    GradedPml {
        /// Layer thickness in cells for the x, y and z axes. All zero is the
        /// same as [`Absorber::None`]. ⚠️ Keeping these independent is what
        /// makes the split wiring testable — see the variant's own note.
        depth: [usize; 3],
        /// Conductivity at the PEC-backed outer face, in normalised units.
        sigma_max: Fix128,
    },
    /// A uniform matched conductivity `σ = σ* ` over the whole lattice.
    ///
    /// Not an absorbing boundary — a lossy medium. It shares the split-field
    /// code path with [`Absorber::GradedPml`], which is what lets the lossy
    /// update be pinned against a closed form: with one `σ` everywhere the
    /// projected amplitude of a cavity mode obeys the three-term recurrence
    /// `q^{n+1} = (2c − b²λ)·q^n − c²·q^{n−1}` exactly, where `c` and `b` are
    /// the coefficients from [`loss_coefficients`].
    Uniform {
        /// Conductivity, in normalised units.
        sigma: Fix128,
    },
}

/// The pair `(ca, cb)` that a lossy leap-frog update uses for one half field.
///
/// `f^{n+1} = ca·f^n + cb·d`, from the semi-implicit (exponentially stable)
/// discretisation of `∂f/∂t + σ·f = d`:
///
/// ```text
/// a  = σ·S/2
/// ca = (1 − a)/(1 + a)
/// cb = S/(1 + a)
/// ```
///
/// `σ = 0` returns `(1, S)` exactly, which is the loss-free update.
///
/// ⚠️ Both coefficients are `O(1)`, so Q64.64 keeps 54–64 significant bits of
/// them across `σ ∈ [10⁻⁴, 128]` — measured against exact rational references
/// with a gap of **0 ULP** (2026-09-30). The fixed-point range problem that
/// forces normalised units on this module is a problem for `ε₀·μ₀ ≈ 1.1e-17`,
/// which is 205 ULP; it does not reach coefficients near one.
#[must_use]
pub fn loss_coefficients(sigma: Fix128, courant: Fix128) -> (Fix128, Fix128) {
    if sigma.is_zero() {
        return (Fix128::ONE, courant);
    }
    let a = (sigma * courant).half();
    let denom = Fix128::ONE + a;
    ((Fix128::ONE - a) / denom, courant / denom)
}

/// The cubic conductivity profile, `σ(u) = σ_max·(u/depth)³`.
///
/// `into2` and `depth2` are **doubled** distances so that a half-integer
/// coordinate stays an exact rational: `into2` is twice the distance from the
/// inner edge of the layer and `depth2` is twice its thickness. `into2 = 0` is
/// the inner edge (no loss) and `into2 = depth2` is the PEC-backed outer face.
///
/// ⚠️ One home on purpose. Both the lattice construction and
/// [`theoretical_pml_reflection`] need this profile, and a formula written twice
/// is a formula that gets fixed once.
fn cubic_graded_sigma(into2: i64, depth2: i64, sigma_max: Fix128) -> Fix128 {
    if depth2 <= 0 || into2 <= 0 {
        return Fix128::ZERO;
    }
    let t = Fix128::from_ratio(into2.min(depth2), depth2);
    sigma_max * t * t * t
}

/// Continuum round-trip reflection of a cubic-graded PEC-backed PML layer.
///
/// `R = exp(−2·∫₀^d σ(u) du)` with the integral taken by the midpoint rule over
/// the `depth` cells, which is where the conductivity samples actually sit. The
/// factor two is the round trip: the wave crosses the layer, reflects off the
/// PEC behind it and crosses back.
///
/// ⚠️ This is the **continuum** figure. The discrete lattice reflects more than
/// this, because a conductivity that steps from cell to cell is itself an
/// impedance discontinuity; the value here is the floor a measurement is
/// compared against, not a number the solver is expected to reach.
#[must_use]
pub fn theoretical_pml_reflection(depth: usize, sigma_max: Fix128) -> Fix128 {
    if depth == 0 {
        return Fix128::ONE;
    }
    let d2 = 2 * depth as i64;
    let mut integral = Fix128::ZERO;
    for cell in 0..depth as i64 {
        // Cell centres measured from the inner edge, doubled: `½, 1½, …`.
        integral = integral + cubic_graded_sigma(2 * cell + 1, d2, sigma_max);
    }
    (Fix128::from_int(-2) * integral).exp()
}

/// The isotropic material of one cell, relative to vacuum.
///
/// `eps_r` and `mu_r` are relative (vacuum is `1`), `sigma` is the electric
/// conductivity in the module's normalised units (the `E`-side loss).
/// [`YeeGrid::with_materials`] requires `eps_r > 0`, `mu_r > 0`, `sigma ≥ 0`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Material {
    /// Relative permittivity `ε_r`.
    pub eps_r: Fix128,
    /// Relative permeability `μ_r`.
    pub mu_r: Fix128,
    /// Electric conductivity `σ`, normalised units.
    pub sigma: Fix128,
}

impl Material {
    /// `ε_r = μ_r = 1`, `σ = 0`.
    pub const VACUUM: Self = Self {
        eps_r: Fix128::ONE,
        mu_r: Fix128::ONE,
        sigma: Fix128::ZERO,
    };

    /// A material from its three constants.
    #[must_use]
    pub const fn new(eps_r: Fix128, mu_r: Fix128, sigma: Fix128) -> Self {
        Self { eps_r, mu_r, sigma }
    }

    /// A loss-free dielectric, `μ_r = 1`, `σ = 0`.
    #[must_use]
    pub const fn dielectric(eps_r: Fix128) -> Self {
        Self {
            eps_r,
            mu_r: Fix128::ONE,
            sigma: Fix128::ZERO,
        }
    }

    /// The refractive index `n = √(ε_r·μ_r)`.
    #[must_use]
    pub fn refractive_index(&self) -> Fix128 {
        (self.eps_r * self.mu_r).sqrt()
    }
}

/// A [`Material`] per cell of an `nx × ny × nz` lattice, vacuum by default.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MaterialMap {
    nx: usize,
    ny: usize,
    nz: usize,
    cells: Vec<Material>,
}

impl MaterialMap {
    /// A map of `nx × ny × nz` vacuum cells.
    ///
    /// A zero dimension is accepted here and reported by
    /// [`YeeGrid::with_materials`] as a dimension mismatch, since no lattice
    /// has a zero dimension.
    #[must_use]
    pub fn vacuum(nx: usize, ny: usize, nz: usize) -> Self {
        Self {
            nx,
            ny,
            nz,
            cells: vec![Material::VACUUM; nx * ny * nz],
        }
    }

    /// Cell counts along each axis.
    #[must_use]
    pub const fn dims(&self) -> (usize, usize, usize) {
        (self.nx, self.ny, self.nz)
    }

    #[inline]
    fn offset(&self, i: usize, j: usize, k: usize) -> usize {
        assert!(
            i < self.nx && j < self.ny && k < self.nz,
            "cell index out of range"
        );
        (i * self.ny + j) * self.nz + k
    }

    /// The material of cell `(i, j, k)`.
    ///
    /// # Panics
    ///
    /// Panics if the cell is outside the map.
    #[must_use]
    pub fn get(&self, i: usize, j: usize, k: usize) -> Material {
        self.cells[self.offset(i, j, k)]
    }

    /// Set the material of cell `(i, j, k)`. Values are validated by
    /// [`YeeGrid::with_materials`], not here.
    ///
    /// # Panics
    ///
    /// Panics if the cell is outside the map.
    pub fn set(&mut self, i: usize, j: usize, k: usize, material: Material) {
        let at = self.offset(i, j, k);
        self.cells[at] = material;
    }

    /// Set every cell in the half-open box `lo ≤ (i, j, k) < hi`.
    ///
    /// # Panics
    ///
    /// Panics if `hi` exceeds the map on some axis or `lo > hi`.
    pub fn fill(&mut self, lo: [usize; 3], hi: [usize; 3], material: Material) {
        let dims = [self.nx, self.ny, self.nz];
        assert!(
            (0..3).all(|a| lo[a] <= hi[a] && hi[a] <= dims[a]),
            "fill box {lo:?}..{hi:?} is not inside the map {dims:?}"
        );
        for i in lo[0]..hi[0] {
            for j in lo[1]..hi[1] {
                for k in lo[2]..hi[2] {
                    self.set(i, j, k, material);
                }
            }
        }
    }
}

/// Why [`YeeGrid::with_materials`] refused a [`MaterialMap`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MaterialError {
    /// The map does not have the lattice's cell counts.
    DimensionMismatch {
        /// `(nx, ny, nz)` of the lattice.
        lattice: (usize, usize, usize),
        /// `(nx, ny, nz)` of the map.
        map: (usize, usize, usize),
    },
    /// A cell has `ε_r ≤ 0` (the first such cell in index order).
    NonPositivePermittivity {
        /// The offending cell.
        cell: (usize, usize, usize),
    },
    /// A cell has `μ_r ≤ 0` (the first such cell in index order).
    NonPositivePermeability {
        /// The offending cell.
        cell: (usize, usize, usize),
    },
    /// A cell has `σ < 0` (the first such cell in index order); a negative
    /// conductivity is a gain medium and grows without bound.
    NegativeConductivity {
        /// The offending cell.
        cell: (usize, usize, usize),
    },
    /// `3·S² > ε_min·μ_min`: the slowest-cell-adjusted Courant bound fails.
    CourantViolated {
        /// The lattice's Courant number `S`.
        courant: Fix128,
        /// The smallest `ε_r` over the cells.
        eps_min: Fix128,
        /// The smallest `μ_r` over the cells.
        mu_min: Fix128,
    },
    /// A sample is both inside the absorber and non-vacuum; the split PML
    /// update has no material coefficients.
    AbsorberOverlap {
        /// The sample's component.
        component: Component,
        /// The sample's index.
        index: (usize, usize, usize),
    },
}

impl fmt::Display for MaterialError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::DimensionMismatch { lattice, map } => write!(
                f,
                "material map is {}x{}x{} but the lattice is {}x{}x{}",
                map.0, map.1, map.2, lattice.0, lattice.1, lattice.2
            ),
            Self::NonPositivePermittivity { cell } => {
                write!(f, "cell {cell:?} has a non-positive permittivity")
            }
            Self::NonPositivePermeability { cell } => {
                write!(f, "cell {cell:?} has a non-positive permeability")
            }
            Self::NegativeConductivity { cell } => {
                write!(f, "cell {cell:?} has a negative conductivity")
            }
            Self::CourantViolated {
                courant,
                eps_min,
                mu_min,
            } => write!(
                f,
                "Courant number {} exceeds sqrt(eps_min*mu_min/3) with eps_min {} and mu_min {}",
                courant.to_f64(),
                eps_min.to_f64(),
                mu_min.to_f64()
            ),
            Self::AbsorberOverlap { component, index } => write!(
                f,
                "{component:?}{index:?} is inside the absorber and is not vacuum"
            ),
        }
    }
}

#[cfg(feature = "std")]
impl std::error::Error for MaterialError {}

/// Why [`YeeGrid::read_state`] refused a byte string.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum YeeStateError {
    /// The leading version is not [`YEE_STATE_VERSION`].
    Version {
        /// Version found in the bytes.
        found: u32,
    },
    /// A cell count is zero, or the lattice it describes does not fit in
    /// `usize`.
    Dimensions,
    /// The option flags carry a bit this version does not define.
    Flags {
        /// Flag byte found in the bytes.
        found: u8,
    },
    /// A flag sample is neither `0` nor `1`.
    Bool {
        /// Byte offset of the sample.
        at: usize,
    },
    /// The bytes end before the state does.
    Truncated {
        /// Bytes the state needs from the offset where it ran out.
        needed: usize,
        /// Bytes that were left.
        left: usize,
    },
    /// Bytes remain after the state.
    Trailing {
        /// Number of bytes left over.
        extra: usize,
    },
}

impl fmt::Display for YeeStateError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Version { found } => write!(
                f,
                "lattice state version {found} is not {YEE_STATE_VERSION}"
            ),
            Self::Dimensions => write!(f, "lattice state has an empty or oversized lattice"),
            Self::Flags { found } => write!(f, "lattice state flags {found:#04x} are not defined"),
            Self::Bool { at } => write!(f, "lattice state byte {at} is a flag but not 0 or 1"),
            Self::Truncated { needed, left } => write!(
                f,
                "lattice state is truncated: {needed} bytes needed, {left} left"
            ),
            Self::Trailing { extra } => {
                write!(f, "lattice state has {extra} trailing bytes")
            }
        }
    }
}

#[cfg(feature = "std")]
impl std::error::Error for YeeStateError {}

/// Version written first by [`YeeGrid::write_state`].
pub const YEE_STATE_VERSION: u32 = 1;

const STATE_SOURCES: u8 = 1;
const STATE_ABSORBER: u8 = 2;
const STATE_MATERIALS: u8 = 4;

fn put_u64(out: &mut Vec<u8>, v: u64) {
    out.extend_from_slice(&v.to_le_bytes());
}

fn put_fixes(out: &mut Vec<u8>, values: &[Fix128]) {
    for v in values {
        out.extend_from_slice(&v.hi.to_le_bytes());
        out.extend_from_slice(&v.lo.to_le_bytes());
    }
}

fn put_bools(out: &mut Vec<u8>, values: &[bool]) {
    out.extend(values.iter().map(|&b| u8::from(b)));
}

/// Reads a [`YeeGrid::write_state`] byte string front to back, checking the
/// length before every allocation so a forged header cannot ask for more
/// memory than the bytes it came with.
struct StateReader<'a> {
    bytes: &'a [u8],
    at: usize,
}

impl<'a> StateReader<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8], YeeStateError> {
        let left = self.bytes.len() - self.at;
        if n > left {
            return Err(YeeStateError::Truncated { needed: n, left });
        }
        let out = &self.bytes[self.at..self.at + n];
        self.at += n;
        Ok(out)
    }

    fn u8(&mut self) -> Result<u8, YeeStateError> {
        Ok(self.take(1)?[0])
    }

    fn u32(&mut self) -> Result<u32, YeeStateError> {
        let mut b = [0u8; 4];
        b.copy_from_slice(self.take(4)?);
        Ok(u32::from_le_bytes(b))
    }

    fn u64(&mut self) -> Result<u64, YeeStateError> {
        let mut b = [0u8; 8];
        b.copy_from_slice(self.take(8)?);
        Ok(u64::from_le_bytes(b))
    }

    fn fixes(&mut self, n: usize) -> Result<Vec<Fix128>, YeeStateError> {
        let len = n.checked_mul(16).ok_or(YeeStateError::Dimensions)?;
        let raw = self.take(len)?;
        Ok(raw
            .chunks_exact(16)
            .map(|c| {
                let mut hi = [0u8; 8];
                let mut lo = [0u8; 8];
                hi.copy_from_slice(&c[..8]);
                lo.copy_from_slice(&c[8..]);
                Fix128 {
                    hi: i64::from_le_bytes(hi),
                    lo: u64::from_le_bytes(lo),
                }
            })
            .collect())
    }

    fn fix(&mut self) -> Result<Fix128, YeeStateError> {
        Ok(self.fixes(1)?[0])
    }

    fn bools(&mut self, n: usize) -> Result<Vec<bool>, YeeStateError> {
        let start = self.at;
        let raw = self.take(n)?;
        raw.iter()
            .enumerate()
            .map(|(i, &b)| match b {
                0 => Ok(false),
                1 => Ok(true),
                _ => Err(YeeStateError::Bool { at: start + i }),
            })
            .collect()
    }

    fn fixes3(&mut self, lens: [usize; 3]) -> Result<[Vec<Fix128>; 3], YeeStateError> {
        Ok([
            self.fixes(lens[0])?,
            self.fixes(lens[1])?,
            self.fixes(lens[2])?,
        ])
    }
}

/// Per-sample material coefficients, `[component axis][sample offset]`.
///
/// ⚠️ Full lattice size whenever a map is installed, even an all-vacuum one:
/// the vacuum samples are what the bit-identity contract is about, so they go
/// through the material path's own vacuum test rather than being elided.
#[derive(Debug, Clone, PartialEq, Eq)]
struct MaterialCoeffs {
    /// `E` sample is non-vacuum (`ε ≠ 1` or `σ ≠ 0`).
    e_active: [Vec<bool>; 3],
    e_ca: [Vec<Fix128>; 3],
    e_cb: [Vec<Fix128>; 3],
    e_eps: [Vec<Fix128>; 3],
    e_sigma: [Vec<Fix128>; 3],
    /// `H` sample is non-vacuum (`μ ≠ 1`).
    h_active: [Vec<bool>; 3],
    /// `S/μ`.
    h_cb: [Vec<Fix128>; 3],
    h_mu: [Vec<Fix128>; 3],
}

/// Arithmetic mean, exact when every value is equal.
fn arithmetic_mean(values: &[Fix128]) -> Fix128 {
    if values.iter().all(|&v| v == values[0]) {
        return values[0];
    }
    let sum = values.iter().fold(Fix128::ZERO, |acc, &v| acc + v);
    sum / Fix128::from_int(values.len() as i64)
}

/// Harmonic mean `n/Σ(1/v)`, exact when every value is equal.
fn harmonic_mean(values: &[Fix128]) -> Fix128 {
    if values.iter().all(|&v| v == values[0]) {
        return values[0];
    }
    let inv = values
        .iter()
        .fold(Fix128::ZERO, |acc, &v| acc + Fix128::ONE / v);
    Fix128::from_int(values.len() as i64) / inv
}

/// `(C_a, C_b)` of the material `E` update, Taflove ch. 3.
fn material_e_coefficients(eps: Fix128, sigma: Fix128, courant: Fix128) -> (Fix128, Fix128) {
    let s_over_eps = courant / eps;
    if sigma.is_zero() {
        return (Fix128::ONE, s_over_eps);
    }
    let a = (sigma * courant).half() / eps;
    let denom = Fix128::ONE + a;
    ((Fix128::ONE - a) / denom, s_over_eps / denom)
}

/// Axis a component points along (`E`) or is normal to (`H`).
const fn component_axis(component: Component) -> usize {
    match component {
        Component::Ex | Component::Hx => 0,
        Component::Ey | Component::Hy => 1,
        Component::Ez | Component::Hz => 2,
    }
}

/// Split half fields and the per-axis loss coefficients that drive them.
///
/// ⚠️ The twelve arrays are **full lattice size**, not PML size: a lattice with
/// a four-cell layer still allocates twelve arrays as large as its six primary
/// ones. The layer is thin but the storage is not proportional to it. Only the
/// coefficient vectors are `O(n)`.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Splits {
    exy: Vec<Fix128>,
    exz: Vec<Fix128>,
    eyz: Vec<Fix128>,
    eyx: Vec<Fix128>,
    ezx: Vec<Fix128>,
    ezy: Vec<Fix128>,
    hxy: Vec<Fix128>,
    hxz: Vec<Fix128>,
    hyz: Vec<Fix128>,
    hyx: Vec<Fix128>,
    hzx: Vec<Fix128>,
    hzy: Vec<Fix128>,
    /// `[axis][coord]` at integer coordinates `0..=n`, where `E` samples sit.
    ca_e: [Vec<Fix128>; 3],
    cb_e: [Vec<Fix128>; 3],
    /// `[axis][coord]` at half-integer coordinates `½..n−½`, where `H` sits.
    ca_h: [Vec<Fix128>; 3],
    cb_h: [Vec<Fix128>; 3],
    lossy_e: [Vec<bool>; 3],
    lossy_h: [Vec<bool>; 3],
}

impl Splits {
    /// The two half fields of `component`, in the order the update writes them.
    fn halves_mut(&mut self, component: Component) -> (&mut Vec<Fix128>, &mut Vec<Fix128>) {
        match component {
            Component::Ex => (&mut self.exy, &mut self.exz),
            Component::Ey => (&mut self.eyz, &mut self.eyx),
            Component::Ez => (&mut self.ezx, &mut self.ezy),
            Component::Hx => (&mut self.hxy, &mut self.hxz),
            Component::Hy => (&mut self.hyz, &mut self.hyx),
            Component::Hz => (&mut self.hzx, &mut self.hzy),
        }
    }
}

/// Current density on edges and charge density on interior nodes.
///
/// Allocated lazily: a lattice that is never given a source never pays for
/// this, and [`YeeGrid::step`] skips the source pass entirely, so a source-free
/// run performs exactly the arithmetic it performed before sources existed.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Sources {
    jx: Vec<Fix128>,
    jy: Vec<Fix128>,
    jz: Vec<Fix128>,
    /// `(nx−1) × (ny−1) × (nz−1)`, indexed by node `(i, j, k)` minus one.
    rho: Vec<Fix128>,
}

/// The field arrays, and whether they are known to hold a flat field. A module of its own,
/// so that there is one way to write an array the flat loop relies on: [`Fields::write`],
/// which forgets the answer.
mod fields {
    use super::{Component, Fix128, Splits};

    #[cfg(not(feature = "std"))]
    use super::{Box, Vec};

    /// Six components, and the split halves of an absorber.
    #[derive(Debug, Clone, PartialEq, Eq)]
    pub(super) struct Arrays {
        pub(super) ex: Vec<Fix128>,
        pub(super) ey: Vec<Fix128>,
        pub(super) ez: Vec<Fix128>,
        pub(super) hx: Vec<Fix128>,
        pub(super) hy: Vec<Fix128>,
        pub(super) hz: Vec<Fix128>,
        pub(super) absorber: Option<Box<Splits>>,
    }

    impl Arrays {
        pub(super) fn slot_mut(&mut self, component: Component) -> &mut Vec<Fix128> {
            match component {
                Component::Ex => &mut self.ex,
                Component::Ey => &mut self.ey,
                Component::Ez => &mut self.ez,
                Component::Hx => &mut self.hx,
                Component::Hy => &mut self.hy,
                Component::Hz => &mut self.hz,
            }
        }

        /// Nothing in `Ex`, `Ey`, `Hz` or in the halves that go with them, and no loss along
        /// z. `Exy`, `Exz`, `Eyz` and `Eyx` don't matter: one cell along z leaves no edge
        /// that reads them.
        fn only_in_plane(&self) -> bool {
            let empty = |v: &[Fix128]| v.iter().all(|x| x.is_zero());
            empty(&self.ex)
                && empty(&self.ey)
                && empty(&self.hz)
                && self.absorber.as_deref().is_none_or(|sp| {
                    !sp.lossy_h[2][0]
                        && empty(&sp.hxz)
                        && empty(&sp.hyz)
                        && empty(&sp.hzx)
                        && empty(&sp.hzy)
                })
        }
    }

    /// What a flat field changes from step to step: `Ez`, `Hx`, `Hy` and their halves.
    pub(super) struct InPlane<'a> {
        pub(super) ez: &'a mut Vec<Fix128>,
        pub(super) hx: &'a mut Vec<Fix128>,
        pub(super) hy: &'a mut Vec<Fix128>,
        pub(super) halves: Option<InPlaneHalves<'a>>,
    }

    /// The halves of [`InPlane`], beside the loss they are advanced with.
    pub(super) struct InPlaneHalves<'a> {
        pub(super) ezx: &'a mut Vec<Fix128>,
        pub(super) ezy: &'a mut Vec<Fix128>,
        pub(super) hxy: &'a mut Vec<Fix128>,
        pub(super) hyx: &'a mut Vec<Fix128>,
        pub(super) ca_e: &'a [Vec<Fix128>; 3],
        pub(super) cb_e: &'a [Vec<Fix128>; 3],
        pub(super) ca_h: &'a [Vec<Fix128>; 3],
        pub(super) cb_h: &'a [Vec<Fix128>; 3],
        pub(super) lossy_e: &'a [Vec<bool>; 3],
        pub(super) lossy_h: &'a [Vec<bool>; 3],
    }

    /// [`Arrays`] with the answer to [`Fields::is_flat`]. The answer follows from the arrays,
    /// so it is neither stored nor compared.
    #[derive(Debug, Clone)]
    pub(super) struct Fields {
        arrays: Arrays,
        /// The arrays are known to hold a flat field; `false` means not known.
        flat: bool,
    }

    impl Fields {
        pub(super) const fn new(arrays: Arrays) -> Self {
            Self {
                arrays,
                flat: false,
            }
        }

        /// Everything, to be written.
        pub(super) fn write(&mut self) -> &mut Arrays {
            self.flat = false;
            &mut self.arrays
        }

        /// The part no flat field can lose its flatness by.
        pub(super) fn in_plane(&mut self) -> InPlane<'_> {
            let a = &mut self.arrays;
            InPlane {
                ez: &mut a.ez,
                hx: &mut a.hx,
                hy: &mut a.hy,
                halves: a.absorber.as_deref_mut().map(|sp| InPlaneHalves {
                    ezx: &mut sp.ezx,
                    ezy: &mut sp.ezy,
                    hxy: &mut sp.hxy,
                    hyx: &mut sp.hyx,
                    ca_e: &sp.ca_e,
                    cb_e: &sp.cb_e,
                    ca_h: &sp.ca_h,
                    cb_h: &sp.cb_h,
                    lossy_e: &sp.lossy_e,
                    lossy_h: &sp.lossy_h,
                }),
            }
        }

        /// Whether a lattice of `nz` cells along z holds a flat field: one cell, and
        /// `Arrays::only_in_plane`. Read from the arrays once, and again after each
        /// [`Fields::write`].
        pub(super) fn is_flat(&mut self, nz: usize) -> bool {
            if self.flat {
                debug_assert!(
                    self.arrays.only_in_plane(),
                    "a field known to be flat isn't"
                );
                return true;
            }
            self.flat = nz == 1 && self.arrays.only_in_plane();
            self.flat
        }

        #[cfg(test)]
        pub(super) const fn known_flat(&self) -> bool {
            self.flat
        }
    }

    impl core::ops::Deref for Fields {
        type Target = Arrays;

        fn deref(&self) -> &Arrays {
            &self.arrays
        }
    }

    impl PartialEq for Fields {
        fn eq(&self, other: &Self) -> bool {
            self.arrays == other.arrays
        }
    }

    impl Eq for Fields {}
}

use fields::{Arrays, Fields, InPlane};

/// A Yee lattice of electromagnetic field, marched by [`YeeGrid::step`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct YeeGrid {
    nx: usize,
    ny: usize,
    nz: usize,
    courant: Fix128,
    fields: Fields,
    sources: Option<Box<Sources>>,
    materials: Option<Box<MaterialCoeffs>>,
}

impl YeeGrid {
    /// Allocate an `nx × ny × nz` cell lattice with all six components zero.
    ///
    /// `courant` is `S = c·Δt/Δx`; see [`COURANT_3D`] and [`cfl_limit_3d`].
    /// The constructor does not reject an unstable `S`, because a caller may
    /// legitimately want to observe the instability — [`cfl_limit_3d`] is the
    /// value to compare against.
    ///
    /// # Panics
    ///
    /// Panics if any dimension is zero.
    #[must_use]
    pub fn new(nx: usize, ny: usize, nz: usize, courant: Fix128) -> Self {
        assert!(
            nx > 0 && ny > 0 && nz > 0,
            "lattice must have a cell in each axis"
        );
        Self {
            nx,
            ny,
            nz,
            courant,
            fields: Fields::new(Arrays {
                ex: vec![Fix128::ZERO; nx * (ny + 1) * (nz + 1)],
                ey: vec![Fix128::ZERO; (nx + 1) * ny * (nz + 1)],
                ez: vec![Fix128::ZERO; (nx + 1) * (ny + 1) * nz],
                hx: vec![Fix128::ZERO; (nx + 1) * ny * nz],
                hy: vec![Fix128::ZERO; nx * (ny + 1) * nz],
                hz: vec![Fix128::ZERO; nx * ny * (nz + 1)],
                absorber: None,
            }),
            sources: None,
            materials: None,
        }
    }

    /// Allocate a lattice with an [`Absorber`] at the walls.
    ///
    /// [`Absorber::None`] is exactly [`YeeGrid::new`]: no split-field storage
    /// is allocated and [`YeeGrid::step`] takes the same branch it takes for a
    /// lattice that has never heard of a PML, so a source-free run is
    /// bit-identical to one from before absorbers existed.
    ///
    /// # Panics
    ///
    /// Panics if any dimension is zero, or if a PML layer is thicker than half
    /// the lattice on some axis — the two layers would overlap and the
    /// conductivity profile would stop being monotone.
    #[must_use]
    pub fn new_with_absorber(
        nx: usize,
        ny: usize,
        nz: usize,
        courant: Fix128,
        absorber: Absorber,
    ) -> Self {
        let mut grid = Self::new(nx, ny, nz, courant);
        let dims = [nx, ny, nz];
        let sigma_at = |axis: usize, coord2: i64| -> Fix128 {
            let n2 = 2 * dims[axis] as i64;
            match absorber {
                Absorber::None => Fix128::ZERO,
                Absorber::Uniform { sigma } => sigma,
                Absorber::GradedPml { depth, sigma_max } => {
                    let d2 = 2 * depth[axis] as i64;
                    let into2 = (d2 - coord2).max(coord2 - (n2 - d2));
                    cubic_graded_sigma(into2, d2, sigma_max)
                }
            }
        };
        if let Absorber::GradedPml { depth, .. } = absorber {
            assert!(
                (0..3).all(|a| 2 * depth[a] <= dims[a]),
                "a PML layer must fit twice into its own axis"
            );
        }
        let inert = match absorber {
            Absorber::None => true,
            Absorber::GradedPml { depth, .. } => depth == [0, 0, 0],
            Absorber::Uniform { .. } => false,
        };
        if inert {
            return grid;
        }

        let mut ca_e = [Vec::new(), Vec::new(), Vec::new()];
        let mut cb_e = [Vec::new(), Vec::new(), Vec::new()];
        let mut ca_h = [Vec::new(), Vec::new(), Vec::new()];
        let mut cb_h = [Vec::new(), Vec::new(), Vec::new()];
        let mut lossy_e = [Vec::new(), Vec::new(), Vec::new()];
        let mut lossy_h = [Vec::new(), Vec::new(), Vec::new()];
        for axis in 0..3 {
            let n = dims[axis];
            for coord in 0..=n {
                // `E` sits at integer coordinates along its two loss axes.
                let sigma = sigma_at(axis, 2 * coord as i64);
                let (ca, cb) = loss_coefficients(sigma, courant);
                ca_e[axis].push(ca);
                cb_e[axis].push(cb);
                lossy_e[axis].push(!sigma.is_zero());
            }
            for coord in 0..n {
                // `H` sits at half-integer coordinates along its two loss axes.
                let sigma = sigma_at(axis, 2 * coord as i64 + 1);
                let (ca, cb) = loss_coefficients(sigma, courant);
                ca_h[axis].push(ca);
                cb_h[axis].push(cb);
                lossy_h[axis].push(!sigma.is_zero());
            }
        }
        let splits = Splits {
            exy: vec![Fix128::ZERO; grid.fields.ex.len()],
            exz: vec![Fix128::ZERO; grid.fields.ex.len()],
            eyz: vec![Fix128::ZERO; grid.fields.ey.len()],
            eyx: vec![Fix128::ZERO; grid.fields.ey.len()],
            ezx: vec![Fix128::ZERO; grid.fields.ez.len()],
            ezy: vec![Fix128::ZERO; grid.fields.ez.len()],
            hxy: vec![Fix128::ZERO; grid.fields.hx.len()],
            hxz: vec![Fix128::ZERO; grid.fields.hx.len()],
            hyz: vec![Fix128::ZERO; grid.fields.hy.len()],
            hyx: vec![Fix128::ZERO; grid.fields.hy.len()],
            hzx: vec![Fix128::ZERO; grid.fields.hz.len()],
            hzy: vec![Fix128::ZERO; grid.fields.hz.len()],
            ca_e,
            cb_e,
            ca_h,
            cb_h,
            lossy_e,
            lossy_h,
        };
        grid.fields.write().absorber = Some(Box::new(splits));
        grid
    }

    /// Give every cell a [`Material`], replacing any map installed before.
    ///
    /// See the module header (`# Materials`) for the update, the averaging
    /// rules and the stability bound. Checks run in this order and the first
    /// failure is returned: map dimensions, then each cell in index order
    /// (`ε_r > 0`, `μ_r > 0`, `σ ≥ 0`), then `3·S² ≤ ε_min·μ_min`, then that
    /// no absorbing sample is non-vacuum.
    ///
    /// An all-vacuum map is accepted and leaves every field bit-identical to a
    /// lattice without one; its samples go through the material path's vacuum
    /// test, they are not elided.
    ///
    /// # Errors
    ///
    /// [`MaterialError`] as listed above; the lattice is consumed either way.
    pub fn with_materials(mut self, map: &MaterialMap) -> Result<Self, MaterialError> {
        let dims = [self.nx, self.ny, self.nz];
        if map.dims() != (self.nx, self.ny, self.nz) {
            return Err(MaterialError::DimensionMismatch {
                lattice: (self.nx, self.ny, self.nz),
                map: map.dims(),
            });
        }
        let mut eps_min = Fix128::ONE;
        let mut mu_min = Fix128::ONE;
        let mut first = true;
        for i in 0..self.nx {
            for j in 0..self.ny {
                for k in 0..self.nz {
                    let m = map.get(i, j, k);
                    let cell = (i, j, k);
                    if m.eps_r <= Fix128::ZERO {
                        return Err(MaterialError::NonPositivePermittivity { cell });
                    }
                    if m.mu_r <= Fix128::ZERO {
                        return Err(MaterialError::NonPositivePermeability { cell });
                    }
                    if m.sigma.is_negative() {
                        return Err(MaterialError::NegativeConductivity { cell });
                    }
                    if first || m.eps_r < eps_min {
                        eps_min = m.eps_r;
                    }
                    if first || m.mu_r < mu_min {
                        mu_min = m.mu_r;
                    }
                    first = false;
                }
            }
        }
        let s = self.courant;
        if Fix128::from_int(3) * s * s > eps_min * mu_min {
            return Err(MaterialError::CourantViolated {
                courant: s,
                eps_min,
                mu_min,
            });
        }

        let mut mc = MaterialCoeffs {
            e_active: Default::default(),
            e_ca: Default::default(),
            e_cb: Default::default(),
            e_eps: Default::default(),
            e_sigma: Default::default(),
            h_active: Default::default(),
            h_cb: Default::default(),
            h_mu: Default::default(),
        };
        // The cells touching a sample: along the sample's own axis an `E` edge
        // lies inside one cell column and an `H` face separates two; along the
        // other axes it is the other way round.
        let around = |p: usize, n: usize| -> ([usize; 2], usize) {
            match (p >= 1, p < n) {
                (true, true) => ([p - 1, p], 2),
                (true, false) => ([p - 1, 0], 1),
                (false, true) => ([p, 0], 1),
                (false, false) => ([0, 0], 0),
            }
        };
        let mut cells = Vec::with_capacity(4);
        for component in [
            Component::Ex,
            Component::Ey,
            Component::Ez,
            Component::Hx,
            Component::Hy,
            Component::Hz,
        ] {
            let axis = component_axis(component);
            let electric = matches!(component, Component::Ex | Component::Ey | Component::Ez);
            let (ni, nj, nk) = self.component_dims(component);
            for i in 0..ni {
                for j in 0..nj {
                    for k in 0..nk {
                        let pos = [i, j, k];
                        let mut lists = [([0usize; 2], 1usize); 3];
                        for d in 0..3 {
                            lists[d] = if (d == axis) == electric {
                                ([pos[d], 0], 1)
                            } else {
                                around(pos[d], dims[d])
                            };
                        }
                        cells.clear();
                        for &ci in &lists[0].0[..lists[0].1] {
                            for &cj in &lists[1].0[..lists[1].1] {
                                for &ck in &lists[2].0[..lists[2].1] {
                                    cells.push(map.get(ci, cj, ck));
                                }
                            }
                        }
                        if electric {
                            let eps: Vec<Fix128> = cells.iter().map(|m| m.eps_r).collect();
                            let sig: Vec<Fix128> = cells.iter().map(|m| m.sigma).collect();
                            let eps = arithmetic_mean(&eps);
                            let sigma = arithmetic_mean(&sig);
                            let (ca, cb) = material_e_coefficients(eps, sigma, s);
                            let active = !(eps == Fix128::ONE && sigma.is_zero());
                            if active && self.is_absorbing(component, i, j, k) {
                                return Err(MaterialError::AbsorberOverlap {
                                    component,
                                    index: (i, j, k),
                                });
                            }
                            mc.e_active[axis].push(active);
                            mc.e_ca[axis].push(ca);
                            mc.e_cb[axis].push(cb);
                            mc.e_eps[axis].push(eps);
                            mc.e_sigma[axis].push(sigma);
                        } else {
                            let mus: Vec<Fix128> = cells.iter().map(|m| m.mu_r).collect();
                            let mu = harmonic_mean(&mus);
                            let active = mu != Fix128::ONE;
                            if active && self.is_absorbing(component, i, j, k) {
                                return Err(MaterialError::AbsorberOverlap {
                                    component,
                                    index: (i, j, k),
                                });
                            }
                            mc.h_active[axis].push(active);
                            mc.h_cb[axis].push(s / mu);
                            mc.h_mu[axis].push(mu);
                        }
                    }
                }
            }
        }
        self.materials = Some(Box::new(mc));
        Ok(self)
    }

    /// The averaged material a field sample is updated with.
    ///
    /// `E` samples report `ε` and `σ` (arithmetic means of the cells around
    /// the edge) with `μ_r = 1`; `H` samples report `μ` (harmonic mean of the
    /// cells sharing the face) with `ε_r = 1`, `σ = 0`. A lattice without a
    /// map reports [`Material::VACUUM`] everywhere.
    ///
    /// # Panics
    ///
    /// Panics if the index is outside [`YeeGrid::component_dims`].
    #[must_use]
    pub fn effective_material(
        &self,
        component: Component,
        i: usize,
        j: usize,
        k: usize,
    ) -> Material {
        let at = self.offset(component, i, j, k);
        let Some(m) = self.materials.as_deref() else {
            return Material::VACUUM;
        };
        let axis = component_axis(component);
        match component {
            Component::Ex | Component::Ey | Component::Ez => Material {
                eps_r: m.e_eps[axis][at],
                mu_r: Fix128::ONE,
                sigma: m.e_sigma[axis][at],
            },
            Component::Hx | Component::Hy | Component::Hz => Material {
                eps_r: Fix128::ONE,
                mu_r: m.h_mu[axis][at],
                sigma: Fix128::ZERO,
            },
        }
    }

    /// The factor in front of `J` on an `E` sample: `C_b` there, `S` in vacuum.
    #[inline]
    fn source_coefficient(&self, axis: usize, at: usize, s: Fix128) -> Fix128 {
        match self.materials.as_deref() {
            Some(m) if m.e_active[axis][at] => m.e_cb[axis][at],
            _ => s,
        }
    }

    /// `ε·E` on one edge, the electric displacement in normalised units.
    #[inline]
    fn d_at(&self, component: Component, i: usize, j: usize, k: usize) -> Fix128 {
        let e = self.get(component, i, j, k);
        match self.materials.as_deref() {
            Some(m) => {
                let axis = component_axis(component);
                let at = self.offset(component, i, j, k);
                if m.e_active[axis][at] {
                    m.e_eps[axis][at] * e
                } else {
                    e
                }
            }
            None => e,
        }
    }

    /// Whether this sample is marched by the lossy split-field update.
    ///
    /// A sample is split when the conductivity is non-zero on at least one of
    /// its **two** loss axes, which for `Ex` are `y` and `z`. That is not a
    /// simplification: in a PML slab normal to `x`, the normal component `Ex`
    /// is the one the layer does not attenuate, so it stays on the lossless
    /// update even though it sits geometrically inside the layer.
    ///
    /// Tests use this to keep the exact invariants — `∇·B = 0` in particular —
    /// on the part of the lattice where they are supposed to hold. ⚠️ A split
    /// half field is book-keeping, not a physical field, so `∇·B` does not
    /// telescope inside the layer and is **not expected to**.
    ///
    /// # Panics
    ///
    /// Panics if the index is outside [`YeeGrid::component_dims`].
    #[must_use]
    pub fn is_absorbing(&self, component: Component, i: usize, j: usize, k: usize) -> bool {
        let _ = self.offset(component, i, j, k);
        let Some(sp) = self.fields.absorber.as_ref() else {
            return false;
        };
        let (axis_a, ca, axis_b, cb) = match component {
            Component::Ex => (1, j, 2, k),
            Component::Ey => (2, k, 0, i),
            Component::Ez => (0, i, 1, j),
            Component::Hx => (1, j, 2, k),
            Component::Hy => (2, k, 0, i),
            Component::Hz => (0, i, 1, j),
        };
        match component {
            Component::Ex | Component::Ey | Component::Ez => {
                sp.lossy_e[axis_a][ca] || sp.lossy_e[axis_b][cb]
            }
            Component::Hx | Component::Hy | Component::Hz => {
                sp.lossy_h[axis_a][ca] || sp.lossy_h[axis_b][cb]
            }
        }
    }

    /// Cell counts along each axis.
    #[must_use]
    pub const fn dims(&self) -> (usize, usize, usize) {
        (self.nx, self.ny, self.nz)
    }

    /// The Courant number this lattice steps with.
    #[must_use]
    pub const fn courant(&self) -> Fix128 {
        self.courant
    }

    /// Sample count of `component` along each axis (see the module header).
    #[must_use]
    pub const fn component_dims(&self, component: Component) -> (usize, usize, usize) {
        match component {
            Component::Ex => (self.nx, self.ny + 1, self.nz + 1),
            Component::Ey => (self.nx + 1, self.ny, self.nz + 1),
            Component::Ez => (self.nx + 1, self.ny + 1, self.nz),
            Component::Hx => (self.nx + 1, self.ny, self.nz),
            Component::Hy => (self.nx, self.ny + 1, self.nz),
            Component::Hz => (self.nx, self.ny, self.nz + 1),
        }
    }

    #[inline]
    fn offset(&self, component: Component, i: usize, j: usize, k: usize) -> usize {
        let (ni, nj, nk) = self.component_dims(component);
        assert!(i < ni && j < nj && k < nk, "field index out of range");
        (i * nj + j) * nk + k
    }

    #[inline]
    fn slot(&self, component: Component) -> &Vec<Fix128> {
        match component {
            Component::Ex => &self.fields.ex,
            Component::Ey => &self.fields.ey,
            Component::Ez => &self.fields.ez,
            Component::Hx => &self.fields.hx,
            Component::Hy => &self.fields.hy,
            Component::Hz => &self.fields.hz,
        }
    }

    /// Read one field sample.
    ///
    /// # Panics
    ///
    /// Panics if the index is outside [`YeeGrid::component_dims`].
    #[must_use]
    pub fn get(&self, component: Component, i: usize, j: usize, k: usize) -> Fix128 {
        self.slot(component)[self.offset(component, i, j, k)]
    }

    /// Write one field sample, for setting up an initial condition.
    ///
    /// # Panics
    ///
    /// Panics if the index is outside [`YeeGrid::component_dims`].
    /// # Split samples
    ///
    /// Only the **sum** of a split sample's two half fields is physical, so any
    /// pair that adds up to `value` is a valid state and a convention has to be
    /// picked. This one puts the whole value in the half the update writes
    /// first (`Exy` for `Ex`, and so on) and zeros the other, because that is
    /// the choice under which `set` then [`YeeGrid::get`] returns the value
    /// unchanged, `set(ZERO)` genuinely empties the sample, and calling `set`
    /// twice is idempotent. Splitting it evenly would satisfy none of the
    /// three, since the halves decay at different rates from the next step on.
    pub fn set(&mut self, component: Component, i: usize, j: usize, k: usize, value: Fix128) {
        let at = self.offset(component, i, j, k);
        let fields = self.fields.write();
        fields.slot_mut(component)[at] = value;
        if let Some(sp) = fields.absorber.as_deref_mut() {
            let (first, second) = sp.halves_mut(component);
            first[at] = value;
            second[at] = Fix128::ZERO;
        }
    }

    // -- sources: J on edges, ρ on interior nodes ---------------------------

    /// Number of **interior** nodes along each axis, `(nx−1, ny−1, nz−1)`.
    ///
    /// A node carries `ρ` and the node divergence `∇·E`, both of which need the
    /// six edges around the node, so only nodes strictly inside the lattice
    /// have them. Node `(i, j, k)` is interior when `1 ≤ i < nx` and likewise
    /// for `j` and `k`; this returns how many such `i`, `j`, `k` there are, so
    /// a lattice thinner than two cells on any axis has none.
    #[must_use]
    pub const fn interior_node_dims(&self) -> (usize, usize, usize) {
        (
            self.nx.saturating_sub(1),
            self.ny.saturating_sub(1),
            self.nz.saturating_sub(1),
        )
    }

    #[inline]
    fn node_offset(&self, i: usize, j: usize, k: usize) -> usize {
        let (ni, nj, nk) = self.interior_node_dims();
        assert!(
            i >= 1 && j >= 1 && k >= 1 && i <= ni && j <= nj && k <= nk,
            "node index is not an interior node"
        );
        ((i - 1) * nj + (j - 1)) * nk + (k - 1)
    }

    /// Whether `component` is written by the `E` update at `(i, j, k)`.
    ///
    /// The tangential `E` on a PEC wall is held at zero, so the samples outside
    /// these ranges are never updated. A current placed on one of them would be
    /// discarded silently, which is why [`YeeGrid::set_current`] rejects it.
    #[inline]
    const fn is_updated_edge(&self, component: Component, i: usize, j: usize, k: usize) -> bool {
        match component {
            Component::Ex => i < self.nx && j >= 1 && j < self.ny && k >= 1 && k < self.nz,
            Component::Ey => i >= 1 && i < self.nx && j < self.ny && k >= 1 && k < self.nz,
            Component::Ez => i >= 1 && i < self.nx && j >= 1 && j < self.ny && k < self.nz,
            Component::Hx | Component::Hy | Component::Hz => false,
        }
    }

    fn sources_mut(&mut self) -> &mut Sources {
        let (ni, nj, nk) = self.interior_node_dims();
        let (nx, ny, nz) = (self.nx, self.ny, self.nz);
        self.sources.get_or_insert_with(|| {
            Box::new(Sources {
                jx: vec![Fix128::ZERO; nx * (ny + 1) * (nz + 1)],
                jy: vec![Fix128::ZERO; (nx + 1) * ny * (nz + 1)],
                jz: vec![Fix128::ZERO; (nx + 1) * (ny + 1) * nz],
                rho: vec![Fix128::ZERO; ni * nj * nk],
            })
        })
    }

    /// Read the current density on an edge; zero if the lattice has no sources.
    ///
    /// # Panics
    ///
    /// Panics if `component` is a magnetic one, or if the index is outside
    /// [`YeeGrid::component_dims`].
    #[must_use]
    pub fn current(&self, component: Component, i: usize, j: usize, k: usize) -> Fix128 {
        assert!(
            matches!(component, Component::Ex | Component::Ey | Component::Ez),
            "current density lives on electric edges, not {component:?}"
        );
        let at = self.offset(component, i, j, k);
        self.sources
            .as_ref()
            .map_or(Fix128::ZERO, |src| match component {
                Component::Ex => src.jx[at],
                Component::Ey => src.jy[at],
                _ => src.jz[at],
            })
    }

    /// Set the current density on an edge, allocating source storage on demand.
    ///
    /// # Panics
    ///
    /// Panics if `component` is a magnetic one, if the index is outside
    /// [`YeeGrid::component_dims`], or if the edge is one the `E` update never
    /// writes (the tangential edges on a PEC wall). The last case would
    /// otherwise be a current that drives nothing and that `∇·J` never sees,
    /// which breaks charge continuity without any visible symptom.
    pub fn set_current(
        &mut self,
        component: Component,
        i: usize,
        j: usize,
        k: usize,
        value: Fix128,
    ) {
        assert!(
            matches!(component, Component::Ex | Component::Ey | Component::Ez),
            "current density lives on electric edges, not {component:?}"
        );
        let at = self.offset(component, i, j, k);
        assert!(
            self.is_updated_edge(component, i, j, k),
            "{component:?}[{i}][{j}][{k}] is tangential to a PEC wall, so a current there would be discarded"
        );
        assert!(
            !self.is_absorbing(component, i, j, k),
            "{component:?}[{i}][{j}][{k}] is a split sample: its value is rebuilt from the two half fields every step, so a current there would be discarded"
        );
        let src = self.sources_mut();
        match component {
            Component::Ex => src.jx[at] = value,
            Component::Ey => src.jy[at] = value,
            Component::Ez => src.jz[at] = value,
            Component::Hx | Component::Hy | Component::Hz => unreachable!(),
        }
    }

    /// Read the charge density on an interior node; zero if there are no sources.
    ///
    /// # Panics
    ///
    /// Panics if `(i, j, k)` is not an interior node — see
    /// [`YeeGrid::interior_node_dims`].
    #[must_use]
    pub fn charge(&self, i: usize, j: usize, k: usize) -> Fix128 {
        let at = self.node_offset(i, j, k);
        self.sources
            .as_ref()
            .map_or(Fix128::ZERO, |src| src.rho[at])
    }

    /// Set the charge density on an interior node, allocating on demand.
    ///
    /// ⚠️ This does **not** adjust `E` to match. Gauss's law is a consequence of
    /// the update rather than a constraint it imposes, so a caller that wants
    /// `∇·E = ρ` to hold has to set up an initial condition in which it does;
    /// [`YeeGrid::gauss_residual`] reports how far off it is.
    ///
    /// # Panics
    ///
    /// Panics if `(i, j, k)` is not an interior node.
    pub fn set_charge(&mut self, i: usize, j: usize, k: usize, value: Fix128) {
        let at = self.node_offset(i, j, k);
        self.sources_mut().rho[at] = value;
    }

    /// Discrete `∇·E` at an interior node, summed over the six edges that meet there.
    ///
    /// In vacuum (normalised units) `D = E`, so this is the left-hand side of
    /// Gauss's law there; with materials the left-hand side is
    /// [`YeeGrid::div_d`]. Every edge it reads is one the `E` update writes, which is what
    /// makes the residual in [`YeeGrid::gauss_residual`] a statement about the
    /// update rather than about the boundary.
    ///
    /// # Panics
    ///
    /// Panics if `(i, j, k)` is not an interior node.
    #[must_use]
    pub fn div_e(&self, i: usize, j: usize, k: usize) -> Fix128 {
        let _ = self.node_offset(i, j, k);
        (self.get(Component::Ex, i, j, k) - self.get(Component::Ex, i - 1, j, k))
            + (self.get(Component::Ey, i, j, k) - self.get(Component::Ey, i, j - 1, k))
            + (self.get(Component::Ez, i, j, k) - self.get(Component::Ez, i, j, k - 1))
    }

    /// Discrete `∇·J` at an interior node, on the same stencil as [`YeeGrid::div_e`].
    ///
    /// ⚠️ Using the *same* stencil is the whole point: `ρ` is marched by
    /// `−S·∇·J` with this operator, so the charge it deposits is exactly the
    /// charge that the `−S·J` term in Ampère's law removes from `∇·E`. A
    /// different stencil on either side would leave a residual that grows with
    /// the current rather than with the step count.
    ///
    /// # Panics
    ///
    /// Panics if `(i, j, k)` is not an interior node.
    #[must_use]
    pub fn div_j(&self, i: usize, j: usize, k: usize) -> Fix128 {
        let _ = self.node_offset(i, j, k);
        let Some(src) = self.sources.as_ref() else {
            return Fix128::ZERO;
        };
        let jx = |i: usize, j: usize, k: usize| src.jx[self.offset(Component::Ex, i, j, k)];
        let jy = |i: usize, j: usize, k: usize| src.jy[self.offset(Component::Ey, i, j, k)];
        let jz = |i: usize, j: usize, k: usize| src.jz[self.offset(Component::Ez, i, j, k)];
        (jx(i, j, k) - jx(i - 1, j, k))
            + (jy(i, j, k) - jy(i, j - 1, k))
            + (jz(i, j, k) - jz(i, j, k - 1))
    }

    /// Discrete `∇·D = ∇·(εE)` at an interior node, on the [`YeeGrid::div_e`] stencil.
    ///
    /// Each edge contributes `ε·E` with the edge's averaged `ε`
    /// ([`YeeGrid::effective_material`]); a vacuum edge contributes `E`
    /// itself, so on a lattice without materials this is bit-identical to
    /// [`YeeGrid::div_e`].
    ///
    /// # Panics
    ///
    /// Panics if `(i, j, k)` is not an interior node.
    #[must_use]
    pub fn div_d(&self, i: usize, j: usize, k: usize) -> Fix128 {
        let _ = self.node_offset(i, j, k);
        (self.d_at(Component::Ex, i, j, k) - self.d_at(Component::Ex, i - 1, j, k))
            + (self.d_at(Component::Ey, i, j, k) - self.d_at(Component::Ey, i, j - 1, k))
            + (self.d_at(Component::Ez, i, j, k) - self.d_at(Component::Ez, i, j, k - 1))
    }

    /// `∇·(εE) − ρ` at an interior node: how far Gauss's law is from holding.
    ///
    /// Without materials `ε = 1` and this is `∇·E − ρ`.
    ///
    /// # Panics
    ///
    /// Panics if `(i, j, k)` is not an interior node.
    #[must_use]
    pub fn gauss_residual(&self, i: usize, j: usize, k: usize) -> Fix128 {
        self.div_d(i, j, k) - self.charge(i, j, k)
    }

    /// Largest `|∇·E − ρ|` over every interior node.
    #[must_use]
    pub fn max_abs_gauss_residual(&self) -> Fix128 {
        let (ni, nj, nk) = self.interior_node_dims();
        let mut worst = Fix128::ZERO;
        for i in 1..=ni {
            for j in 1..=nj {
                for k in 1..=nk {
                    let r = self.gauss_residual(i, j, k).abs();
                    if r > worst {
                        worst = r;
                    }
                }
            }
        }
        worst
    }

    /// Sum of `ρ` over every interior node.
    ///
    /// Addition in [`Fix128`] does not round, so this sum is exact whatever the
    /// summands are; the only inexactness a conservation test can see is in how
    /// `ρ` itself was marched.
    #[must_use]
    pub fn total_charge(&self) -> Fix128 {
        self.sources.as_ref().map_or(Fix128::ZERO, |src| {
            src.rho.iter().fold(Fix128::ZERO, |acc, &r| acc + r)
        })
    }

    /// Advance the field by one time step (`H` half step, then `E` full step).
    ///
    /// The lattice is swept in index order, so the result is bit-identical on
    /// every target.
    ///
    /// With sources present a third pass applies `−S·J` to `E` and `−S·∇·J` to
    /// `ρ`. It is a separate pass rather than a term folded into the `E` loops
    /// because [`Fix128`] addition does not round: `(E + S·curl) − S·J` and
    /// `E + (S·curl − S·J)` are the same bit pattern, so splitting it costs
    /// nothing and leaves the source-free loops literally untouched.
    ///
    /// A lattice one cell thick that holds only `Ez`, `Hx` and `Hy` takes a loop over those
    /// three; every other lattice takes the loop over all six. The bits are the same.
    pub fn step(&mut self) {
        let _flat = self.advance();
    }

    /// [`YeeGrid::step`]; `true` if the field took the flat loop.
    fn advance(&mut self) -> bool {
        let flat = self.fields.is_flat(self.nz);
        if flat {
            self.step_flat();
        } else {
            self.step_fields();
        }
        if self.sources.is_some() {
            self.apply_sources();
        }
        flat
    }

    /// The samples a flat field carries from step to step: `Ez`, `Hx`, `Hy` and, with an
    /// absorber, their split halves. Not the coefficients, nor the currents.
    pub(crate) fn flat_state(&self) -> Vec<&Vec<Fix128>> {
        let mut all = vec![&self.fields.ez, &self.fields.hx, &self.fields.hy];
        if let Some(sp) = self.fields.absorber.as_deref() {
            all.extend([&sp.ezx, &sp.ezy, &sp.hxy, &sp.hyx]);
        }
        all
    }

    /// [`YeeGrid::flat_state`], to be written.
    pub(crate) fn flat_state_mut(&mut self) -> Vec<&mut Vec<Fix128>> {
        let fields::InPlane { ez, hx, hy, halves } = self.fields.in_plane();
        let mut all = vec![ez, hx, hy];
        if let Some(sp) = halves {
            all.extend([sp.ezx, sp.ezy, sp.hxy, sp.hyx]);
        }
        all
    }

    /// [`YeeGrid::step_fields`] for a lattice where [`Fields::is_flat`] holds: `Ez`, `Hx` and
    /// `Hy` only, the terms with `Ex`, `Ey` and `Hz` left out because they are zero.
    ///
    /// The law stands in this file twice. `flat_loop_tests` steps the same lattices through
    /// both loops and compares every bit of the state, so a change here needs the same change
    /// there. With one cell along z a row of `Ez` or `Hy` has `ny + 1` samples, one of `Hx` has
    /// `ny`.
    fn step_flat(&mut self) {
        let Self {
            nx,
            ny,
            courant,
            fields,
            materials,
            ..
        } = self;
        let InPlane {
            ez,
            hx,
            hy,
            halves: mut ab,
        } = fields.in_plane();
        let (nx, ny, w) = (*nx, *ny, *ny + 1);
        let s = *courant;
        let mat = materials.as_deref();

        // Hx -= S * dEz/dy
        for i in 0..=nx {
            let e = &ez[i * w..(i + 1) * w];
            let row = i * ny..(i + 1) * ny;
            let h = &mut hx[row.clone()];
            let mu = mat.map(|m| (&m.h_active[0][row.clone()], &m.h_cb[0][row.clone()]));
            let mut loss = ab.as_mut().map(|sp| {
                let (lossy, ca, cb) = (&sp.lossy_h[1][..], &sp.ca_h[1][..], &sp.cb_h[1][..]);
                (lossy, ca, cb, &mut sp.hxy[row])
            });
            for j in 0..ny {
                let a = e[j + 1] - e[j];
                match loss.as_mut() {
                    Some((lossy, ca, cb, half)) if lossy[j] => {
                        half[j] = ca[j] * half[j] - cb[j] * a;
                        h[j] = half[j];
                    }
                    _ => match mu {
                        Some((active, cb)) if active[j] => h[j] = h[j] - cb[j] * a,
                        _ => h[j] = h[j] - s * a,
                    },
                }
            }
        }
        // Hy += S * dEz/dx, written with the signs of the general loop
        for i in 0..nx {
            let (e0, e1) = ez[i * w..(i + 2) * w].split_at(w);
            let row = i * w..(i + 1) * w;
            let h = &mut hy[row.clone()];
            if let Some(sp) = ab.as_mut().filter(|sp| sp.lossy_h[0][i]) {
                let (ca, cb) = (sp.ca_h[0][i], sp.cb_h[0][i]);
                let half = &mut sp.hyx[row];
                for j in 0..w {
                    half[j] = ca * half[j] + cb * (e1[j] - e0[j]);
                    h[j] = half[j];
                }
                continue;
            }
            let mu = mat.map(|m| (&m.h_active[1][row.clone()], &m.h_cb[1][row.clone()]));
            for j in 0..w {
                let curl = Fix128::ZERO - (e1[j] - e0[j]);
                match mu {
                    Some((active, cb)) if active[j] => h[j] = h[j] - cb[j] * curl,
                    _ => h[j] = h[j] - s * curl,
                }
            }
        }
        // Ez += S * (dHy/dx - dHx/dy), inside the walls
        for i in 1..nx {
            let (y0, y1) = hy[(i - 1) * w..(i + 1) * w].split_at(w);
            let x = &hx[i * ny..(i + 1) * ny];
            let row = i * w..(i + 1) * w;
            let e = &mut ez[row.clone()];
            let glass = mat.map(|m| {
                let r = row.clone();
                (
                    &m.e_active[2][r.clone()],
                    &m.e_ca[2][r.clone()],
                    &m.e_cb[2][r],
                )
            });
            let mut loss = ab.as_mut().map(|sp| {
                let along_x = (sp.lossy_e[0][i], sp.ca_e[0][i], sp.cb_e[0][i]);
                let along_y = (&sp.lossy_e[1][..], &sp.ca_e[1][..], &sp.cb_e[1][..]);
                let halves = (&mut sp.ezx[row.clone()], &mut sp.ezy[row]);
                (along_x, along_y, halves)
            });
            for j in 1..ny {
                let a = y1[j] - y0[j];
                let b = x[j] - x[j - 1];
                match loss.as_mut() {
                    Some((lx, ly, (ezx, ezy))) if lx.0 || ly.0[j] => {
                        ezx[j] = lx.1 * ezx[j] + lx.2 * a;
                        ezy[j] = ly.1[j] * ezy[j] - ly.2[j] * b;
                        e[j] = ezx[j] + ezy[j];
                    }
                    _ => match glass {
                        Some((active, ca, cb)) if active[j] => {
                            e[j] = ca[j] * e[j] + cb[j] * (a - b);
                        }
                        _ => e[j] = e[j] + s * (a - b),
                    },
                }
            }
        }
    }

    /// The source term: `E −= C_b·J` on updated edges (`C_b = S` in vacuum),
    /// `ρ −= S·(∇·J)` on nodes.
    ///
    /// ⚠️ The edge ranges are the same ones the `E` update writes, so a PEC
    /// wall stays at zero. [`YeeGrid::set_current`] rejects the other edges, so
    /// every `J` sample that exists here is both applied to an `E` sample and
    /// read by some `∇·J` — which is what makes the two cancel.
    fn apply_sources(&mut self) {
        let s = self.courant;
        let (nx, ny, nz) = (self.nx, self.ny, self.nz);

        // ρ first: it reads J only, and the E pass below does not touch J, so
        // the order is immaterial — but reading ρ's input before E changes
        // keeps the two halves independent to a reader as well.
        let (ni, nj, nk) = self.interior_node_dims();
        for i in 1..=ni {
            for j in 1..=nj {
                for k in 1..=nk {
                    let d = self.div_j(i, j, k);
                    let at = self.node_offset(i, j, k);
                    let src = self.sources_mut();
                    src.rho[at] = src.rho[at] - s * d;
                }
            }
        }

        for i in 0..nx {
            for j in 1..ny {
                for k in 1..nz {
                    let at = self.offset(Component::Ex, i, j, k);
                    let j_here = self.sources.as_ref().map_or(Fix128::ZERO, |v| v.jx[at]);
                    if j_here.is_zero() {
                        continue;
                    }
                    let coef = self.source_coefficient(0, at, s);
                    self.fields.write().ex[at] = self.fields.ex[at] - coef * j_here;
                }
            }
        }
        for i in 1..nx {
            for j in 0..ny {
                for k in 1..nz {
                    let at = self.offset(Component::Ey, i, j, k);
                    let j_here = self.sources.as_ref().map_or(Fix128::ZERO, |v| v.jy[at]);
                    if j_here.is_zero() {
                        continue;
                    }
                    let coef = self.source_coefficient(1, at, s);
                    self.fields.write().ey[at] = self.fields.ey[at] - coef * j_here;
                }
            }
        }
        for i in 1..nx {
            for j in 1..ny {
                for k in 0..nz {
                    let at = self.offset(Component::Ez, i, j, k);
                    let j_here = self.sources.as_ref().map_or(Fix128::ZERO, |v| v.jz[at]);
                    if j_here.is_zero() {
                        continue;
                    }
                    let coef = self.source_coefficient(2, at, s);
                    self.fields.in_plane().ez[at] = self.fields.ez[at] - coef * j_here;
                }
            }
        }
    }

    /// The curl pair of updates, with the split-field branch folded in.
    ///
    /// ⚠️ Each curl appears **once**. The lossless arm is the expression this
    /// module has always used, character for character, which is what keeps a
    /// lattice without an absorber bit-identical: [`Fix128`] multiplication
    /// rounds, so `S·a + S·b` is not the same bit pattern as `S·(a + b)`
    /// (measured: 37.6% of random pairs differ at `S = 1/2`, always by 1 ULP).
    /// Only the grouping matters: the rounding is odd, `(−a)·b == −(a·b)`.
    /// Rewriting the lossless arm to look more like the lossy one would quietly
    /// break the exact cavity oracles.
    ///
    /// [`YeeGrid::step_flat`] holds the same law again for `Ez`, `Hx`, `Hy` in a lattice one
    /// cell thick; `flat_loop_tests` ties the two bit for bit.
    fn step_fields(&mut self) {
        let Self {
            nx,
            ny,
            nz,
            courant,
            fields,
            sources: _,
            materials,
        } = self;
        let Arrays {
            ex,
            ey,
            ez,
            hx,
            hy,
            hz,
            absorber,
        } = fields.write();
        let (nx, ny, nz) = (*nx, *ny, *nz);
        let s = *courant;
        let mut ab = absorber.as_deref_mut();
        let mat = materials.as_deref();

        // Strides: index (i, j, k) of a component with sample counts
        // (ni, nj, nk) lives at (i·nj + j)·nk + k.
        let (ex_i, ex_j) = ((ny + 1) * (nz + 1), nz + 1);
        let (ey_i, ey_j) = (ny * (nz + 1), nz + 1);
        let (ez_i, ez_j) = ((ny + 1) * nz, nz);
        let (hx_i, hx_j) = (ny * nz, nz);
        let (hy_i, hy_j) = ((ny + 1) * nz, nz);
        let (hz_i, hz_j) = (ny * (nz + 1), nz + 1);

        // H^{n+1/2} = H^{n-1/2} - S·(∇×E)^n. Every index is in range for the
        // whole H lattice, so there is no boundary case here.
        // (∇×E)_x = ∂Ez/∂y - ∂Ey/∂z; Hxy carries -∂Ez/∂y, Hxz carries +∂Ey/∂z.
        for i in 0..=nx {
            for j in 0..ny {
                for k in 0..nz {
                    let a = ez[i * ez_i + (j + 1) * ez_j + k] - ez[i * ez_i + j * ez_j + k];
                    let b = ey[i * ey_i + j * ey_j + (k + 1)] - ey[i * ey_i + j * ey_j + k];
                    let curl = a - b;
                    let at = i * hx_i + j * hx_j + k;
                    match ab.as_deref_mut() {
                        Some(sp) if sp.lossy_h[1][j] || sp.lossy_h[2][k] => {
                            sp.hxy[at] = sp.ca_h[1][j] * sp.hxy[at] - sp.cb_h[1][j] * a;
                            sp.hxz[at] = sp.ca_h[2][k] * sp.hxz[at] + sp.cb_h[2][k] * b;
                            hx[at] = sp.hxy[at] + sp.hxz[at];
                        }
                        _ => match mat {
                            Some(m) if m.h_active[0][at] => {
                                hx[at] = hx[at] - m.h_cb[0][at] * curl;
                            }
                            _ => hx[at] = hx[at] - s * curl,
                        },
                    }
                }
            }
        }
        // (∇×E)_y = ∂Ex/∂z - ∂Ez/∂x; Hyz carries -∂Ex/∂z, Hyx carries +∂Ez/∂x.
        for i in 0..nx {
            for j in 0..=ny {
                for k in 0..nz {
                    let a = ex[i * ex_i + j * ex_j + (k + 1)] - ex[i * ex_i + j * ex_j + k];
                    let b = ez[(i + 1) * ez_i + j * ez_j + k] - ez[i * ez_i + j * ez_j + k];
                    let curl = a - b;
                    let at = i * hy_i + j * hy_j + k;
                    match ab.as_deref_mut() {
                        Some(sp) if sp.lossy_h[2][k] || sp.lossy_h[0][i] => {
                            sp.hyz[at] = sp.ca_h[2][k] * sp.hyz[at] - sp.cb_h[2][k] * a;
                            sp.hyx[at] = sp.ca_h[0][i] * sp.hyx[at] + sp.cb_h[0][i] * b;
                            hy[at] = sp.hyz[at] + sp.hyx[at];
                        }
                        _ => match mat {
                            Some(m) if m.h_active[1][at] => {
                                hy[at] = hy[at] - m.h_cb[1][at] * curl;
                            }
                            _ => hy[at] = hy[at] - s * curl,
                        },
                    }
                }
            }
        }
        // (∇×E)_z = ∂Ey/∂x - ∂Ex/∂y; Hzx carries -∂Ey/∂x, Hzy carries +∂Ex/∂y.
        for i in 0..nx {
            for j in 0..ny {
                for k in 0..=nz {
                    let a = ey[(i + 1) * ey_i + j * ey_j + k] - ey[i * ey_i + j * ey_j + k];
                    let b = ex[i * ex_i + (j + 1) * ex_j + k] - ex[i * ex_i + j * ex_j + k];
                    let curl = a - b;
                    let at = i * hz_i + j * hz_j + k;
                    match ab.as_deref_mut() {
                        Some(sp) if sp.lossy_h[0][i] || sp.lossy_h[1][j] => {
                            sp.hzx[at] = sp.ca_h[0][i] * sp.hzx[at] - sp.cb_h[0][i] * a;
                            sp.hzy[at] = sp.ca_h[1][j] * sp.hzy[at] + sp.cb_h[1][j] * b;
                            hz[at] = sp.hzx[at] + sp.hzy[at];
                        }
                        _ => match mat {
                            Some(m) if m.h_active[2][at] => {
                                hz[at] = hz[at] - m.h_cb[2][at] * curl;
                            }
                            _ => hz[at] = hz[at] - s * curl,
                        },
                    }
                }
            }
        }

        // E^{n+1} = E^n + S·(∇×H)^{n+1/2}, interior only: the tangential E on a
        // PEC wall is held at zero and is never written.
        // (∇×H)_x = ∂Hz/∂y - ∂Hy/∂z; Exy carries +∂Hz/∂y, Exz carries -∂Hy/∂z.
        for i in 0..nx {
            for j in 1..ny {
                for k in 1..nz {
                    let a = hz[i * hz_i + j * hz_j + k] - hz[i * hz_i + (j - 1) * hz_j + k];
                    let b = hy[i * hy_i + j * hy_j + k] - hy[i * hy_i + j * hy_j + (k - 1)];
                    let curl = a - b;
                    let at = i * ex_i + j * ex_j + k;
                    match ab.as_deref_mut() {
                        Some(sp) if sp.lossy_e[1][j] || sp.lossy_e[2][k] => {
                            sp.exy[at] = sp.ca_e[1][j] * sp.exy[at] + sp.cb_e[1][j] * a;
                            sp.exz[at] = sp.ca_e[2][k] * sp.exz[at] - sp.cb_e[2][k] * b;
                            ex[at] = sp.exy[at] + sp.exz[at];
                        }
                        _ => match mat {
                            Some(m) if m.e_active[0][at] => {
                                ex[at] = m.e_ca[0][at] * ex[at] + m.e_cb[0][at] * curl;
                            }
                            _ => ex[at] = ex[at] + s * curl,
                        },
                    }
                }
            }
        }
        // (∇×H)_y = ∂Hx/∂z - ∂Hz/∂x; Eyz carries +∂Hx/∂z, Eyx carries -∂Hz/∂x.
        for i in 1..nx {
            for j in 0..ny {
                for k in 1..nz {
                    let a = hx[i * hx_i + j * hx_j + k] - hx[i * hx_i + j * hx_j + (k - 1)];
                    let b = hz[i * hz_i + j * hz_j + k] - hz[(i - 1) * hz_i + j * hz_j + k];
                    let curl = a - b;
                    let at = i * ey_i + j * ey_j + k;
                    match ab.as_deref_mut() {
                        Some(sp) if sp.lossy_e[2][k] || sp.lossy_e[0][i] => {
                            sp.eyz[at] = sp.ca_e[2][k] * sp.eyz[at] + sp.cb_e[2][k] * a;
                            sp.eyx[at] = sp.ca_e[0][i] * sp.eyx[at] - sp.cb_e[0][i] * b;
                            ey[at] = sp.eyz[at] + sp.eyx[at];
                        }
                        _ => match mat {
                            Some(m) if m.e_active[1][at] => {
                                ey[at] = m.e_ca[1][at] * ey[at] + m.e_cb[1][at] * curl;
                            }
                            _ => ey[at] = ey[at] + s * curl,
                        },
                    }
                }
            }
        }
        // (∇×H)_z = ∂Hy/∂x - ∂Hx/∂y; Ezx carries +∂Hy/∂x, Ezy carries -∂Hx/∂y.
        for i in 1..nx {
            for j in 1..ny {
                for k in 0..nz {
                    let a = hy[i * hy_i + j * hy_j + k] - hy[(i - 1) * hy_i + j * hy_j + k];
                    let b = hx[i * hx_i + j * hx_j + k] - hx[i * hx_i + (j - 1) * hx_j + k];
                    let curl = a - b;
                    let at = i * ez_i + j * ez_j + k;
                    match ab.as_deref_mut() {
                        Some(sp) if sp.lossy_e[0][i] || sp.lossy_e[1][j] => {
                            sp.ezx[at] = sp.ca_e[0][i] * sp.ezx[at] + sp.cb_e[0][i] * a;
                            sp.ezy[at] = sp.ca_e[1][j] * sp.ezy[at] - sp.cb_e[1][j] * b;
                            ez[at] = sp.ezx[at] + sp.ezy[at];
                        }
                        _ => match mat {
                            Some(m) if m.e_active[2][at] => {
                                ez[at] = m.e_ca[2][at] * ez[at] + m.e_cb[2][at] * curl;
                            }
                            _ => ez[at] = ez[at] + s * curl,
                        },
                    }
                }
            }
        }
    }

    /// Discrete `∇·B` on cell `(i, j, k)`, summed over the cell's six faces.
    ///
    /// ⚠️ The contract is **a small bounded residual, not zero, and the residual
    /// is not a defect.** On a Yee lattice `∇·(∇×E)` telescopes to zero, and it
    /// would do so exactly if the arithmetic were exact — the identity is
    /// structural, not approximate. What breaks it is that [`Fix128`]
    /// multiplication **rounds**, so `Σ(face·S)` is not `(Σface)·S` (at most
    /// 3 ULP apart per application). The residual is a property of Q64.64, not
    /// of the update. While the product still rounded down it grew by about one
    /// ULP per step: 466 ULP after 500 steps on a PEC lattice, 31 ULP after 200
    /// steps over the loss-free cells of a PML lattice. Not measured again
    /// since it rounds to the nearest.
    /// ⚠️ A reader who expects the textbook "exactly zero" will read those
    /// numbers as a bug and go looking for one.
    ///
    /// ⚠️ Inside an absorbing layer the residual is **not** bounded like that
    /// and is not meant to be: a split half field is book-keeping rather than a
    /// component of `B`, and the two halves of a face carry different decay
    /// coefficients, so the face sum has nothing to telescope. Measured on the
    /// same lattice, the whole-lattice maximum is 8e-4 — about 1.5e16 ULP,
    /// fourteen orders above the loss-free cells. That gap is why
    /// `div_b_stays_bounded_outside_the_layer` restricts itself with
    /// [`YeeGrid::is_absorbing`], and why it also asserts that the unrestricted
    /// maximum is larger: without that second assertion the restriction would
    /// be indistinguishable from a decoration that quietly hides a real
    /// regression.
    ///
    /// # Panics
    ///
    /// Panics if the cell index is outside the lattice.
    #[must_use]
    pub fn div_b(&self, i: usize, j: usize, k: usize) -> Fix128 {
        assert!(
            i < self.nx && j < self.ny && k < self.nz,
            "cell index out of range"
        );
        (self.get(Component::Hx, i + 1, j, k) - self.get(Component::Hx, i, j, k))
            + (self.get(Component::Hy, i, j + 1, k) - self.get(Component::Hy, i, j, k))
            + (self.get(Component::Hz, i, j, k + 1) - self.get(Component::Hz, i, j, k))
    }

    /// Largest `|∇·B|` over every cell.
    #[must_use]
    pub fn max_abs_div_b(&self) -> Fix128 {
        let mut worst = Fix128::ZERO;
        for i in 0..self.nx {
            for j in 0..self.ny {
                for k in 0..self.nz {
                    let d = self.div_b(i, j, k).abs();
                    if d > worst {
                        worst = d;
                    }
                }
            }
        }
        worst
    }

    /// Largest `|value|` over every sample of every component.
    ///
    /// Intended as a stability probe: below the Courant limit this stays
    /// bounded, above it grows without bound.
    #[must_use]
    pub fn max_abs_field(&self) -> Fix128 {
        [
            &self.fields.ex,
            &self.fields.ey,
            &self.fields.ez,
            &self.fields.hx,
            &self.fields.hy,
            &self.fields.hz,
        ]
        .iter()
        .flat_map(|v| v.iter())
        .fold(Fix128::ZERO, |worst, &v| {
            let a = v.abs();
            if a > worst {
                a
            } else {
                worst
            }
        })
    }

    // -- state: the exact lattice as bytes ------------------------------------

    /// Append the whole lattice to `out`, every word of it.
    ///
    /// That is the six field components, and whichever of the current and
    /// charge densities, the absorber's split half fields and loss
    /// coefficients, and the material coefficients the lattice carries.
    /// [`YeeGrid::read_state`] gives back a lattice equal to this one, so
    /// both step to the same bits from then on.
    ///
    /// ⚠️ Rebuilding a lattice from [`YeeGrid::get`] and [`YeeGrid::set`]
    /// does not do this when an absorber is present. Only the sum of a split
    /// sample's two halves is visible, and `set` puts all of it in the first
    /// half, so the rebuilt lattice takes different bits from its next step.
    ///
    /// Layout, little-endian: version `u32`, `nx` `ny` `nz` as `u64`, the
    /// Courant number, an option byte (`1` sources, `2` absorber, `4`
    /// materials), then `Ex Ey Ez Hx Hy Hz`. Then, if present: `Jx Jy Jz ρ`;
    /// the twelve half fields in the order `Exy Exz Eyz Eyx Ezx Ezy Hxy Hxz Hyz Hyx Hzx Hzy` and, per axis, `C_a C_b` at
    /// the `E` coordinates, `C_a C_b` at the `H` coordinates and the two
    /// lossy flags; and, per axis, the `E` flags and `C_a C_b ε σ`, then the
    /// `H` flags and `S/μ` `μ`. A [`Fix128`] is `hi` (`i64`) then `lo` (`u64`).
    /// A flag is one byte, `0` or `1`.
    pub fn write_state(&self, out: &mut Vec<u8>) {
        out.extend_from_slice(&YEE_STATE_VERSION.to_le_bytes());
        for n in [self.nx, self.ny, self.nz] {
            put_u64(out, n as u64);
        }
        put_fixes(out, &[self.courant]);
        let mut flags = 0u8;
        if self.sources.is_some() {
            flags |= STATE_SOURCES;
        }
        if self.fields.absorber.is_some() {
            flags |= STATE_ABSORBER;
        }
        if self.materials.is_some() {
            flags |= STATE_MATERIALS;
        }
        out.push(flags);
        for v in [
            &self.fields.ex,
            &self.fields.ey,
            &self.fields.ez,
            &self.fields.hx,
            &self.fields.hy,
            &self.fields.hz,
        ] {
            put_fixes(out, v);
        }
        if let Some(src) = self.sources.as_deref() {
            for v in [&src.jx, &src.jy, &src.jz, &src.rho] {
                put_fixes(out, v);
            }
        }
        if let Some(sp) = self.fields.absorber.as_deref() {
            for v in [
                &sp.exy, &sp.exz, &sp.eyz, &sp.eyx, &sp.ezx, &sp.ezy, &sp.hxy, &sp.hxz, &sp.hyz,
                &sp.hyx, &sp.hzx, &sp.hzy,
            ] {
                put_fixes(out, v);
            }
            for axis in 0..3 {
                put_fixes(out, &sp.ca_e[axis]);
                put_fixes(out, &sp.cb_e[axis]);
                put_fixes(out, &sp.ca_h[axis]);
                put_fixes(out, &sp.cb_h[axis]);
                put_bools(out, &sp.lossy_e[axis]);
                put_bools(out, &sp.lossy_h[axis]);
            }
        }
        if let Some(mc) = self.materials.as_deref() {
            for axis in 0..3 {
                put_bools(out, &mc.e_active[axis]);
                put_fixes(out, &mc.e_ca[axis]);
                put_fixes(out, &mc.e_cb[axis]);
                put_fixes(out, &mc.e_eps[axis]);
                put_fixes(out, &mc.e_sigma[axis]);
            }
            for axis in 0..3 {
                put_bools(out, &mc.h_active[axis]);
                put_fixes(out, &mc.h_cb[axis]);
                put_fixes(out, &mc.h_mu[axis]);
            }
        }
    }

    /// The lattice [`YeeGrid::write_state`] wrote into `bytes`.
    ///
    /// The bytes must be exactly one state: every length follows from the
    /// cell counts and the option byte, and nothing may follow the state.
    /// The coefficients are taken as written, not recomputed, so the lattice
    /// is the writer's, word for word.
    ///
    /// # Errors
    ///
    /// A [`YeeStateError`] for a wrong version, an empty or oversized
    /// lattice, an undefined option bit, a flag byte other than `0` or `1`,
    /// bytes that end early, or bytes left over.
    pub fn read_state(bytes: &[u8]) -> Result<Self, YeeStateError> {
        let mut r = StateReader { bytes, at: 0 };
        let version = r.u32()?;
        if version != YEE_STATE_VERSION {
            return Err(YeeStateError::Version { found: version });
        }
        let mut dims = [0usize; 3];
        for d in &mut dims {
            *d = usize::try_from(r.u64()?).map_err(|_| YeeStateError::Dimensions)?;
        }
        let [nx, ny, nz] = dims;
        if nx == 0 || ny == 0 || nz == 0 {
            return Err(YeeStateError::Dimensions);
        }
        let volume = |a: usize, b: usize, c: usize| {
            a.checked_mul(b)
                .and_then(|ab| ab.checked_mul(c))
                .ok_or(YeeStateError::Dimensions)
        };
        let (px, py, pz) = (
            nx.checked_add(1).ok_or(YeeStateError::Dimensions)?,
            ny.checked_add(1).ok_or(YeeStateError::Dimensions)?,
            nz.checked_add(1).ok_or(YeeStateError::Dimensions)?,
        );
        let e_len = [
            volume(nx, py, pz)?,
            volume(px, ny, pz)?,
            volume(px, py, nz)?,
        ];
        let h_len = [
            volume(px, ny, nz)?,
            volume(nx, py, nz)?,
            volume(nx, ny, pz)?,
        ];
        let courant = r.fix()?;
        let flags = r.u8()?;
        if flags & !(STATE_SOURCES | STATE_ABSORBER | STATE_MATERIALS) != 0 {
            return Err(YeeStateError::Flags { found: flags });
        }
        let [ex, ey, ez] = r.fixes3(e_len)?;
        let [hx, hy, hz] = r.fixes3(h_len)?;
        let sources = if flags & STATE_SOURCES == 0 {
            None
        } else {
            let [jx, jy, jz] = r.fixes3(e_len)?;
            let rho = r.fixes(volume(nx - 1, ny - 1, nz - 1)?)?;
            Some(Box::new(Sources { jx, jy, jz, rho }))
        };
        let absorber = if flags & STATE_ABSORBER == 0 {
            None
        } else {
            let [exy, exz] = [r.fixes(e_len[0])?, r.fixes(e_len[0])?];
            let [eyz, eyx] = [r.fixes(e_len[1])?, r.fixes(e_len[1])?];
            let [ezx, ezy] = [r.fixes(e_len[2])?, r.fixes(e_len[2])?];
            let [hxy, hxz] = [r.fixes(h_len[0])?, r.fixes(h_len[0])?];
            let [hyz, hyx] = [r.fixes(h_len[1])?, r.fixes(h_len[1])?];
            let [hzx, hzy] = [r.fixes(h_len[2])?, r.fixes(h_len[2])?];
            let mut ca_e: [Vec<Fix128>; 3] = Default::default();
            let mut cb_e: [Vec<Fix128>; 3] = Default::default();
            let mut ca_h: [Vec<Fix128>; 3] = Default::default();
            let mut cb_h: [Vec<Fix128>; 3] = Default::default();
            let mut lossy_e: [Vec<bool>; 3] = Default::default();
            let mut lossy_h: [Vec<bool>; 3] = Default::default();
            for axis in 0..3 {
                let n = dims[axis];
                ca_e[axis] = r.fixes(n + 1)?;
                cb_e[axis] = r.fixes(n + 1)?;
                ca_h[axis] = r.fixes(n)?;
                cb_h[axis] = r.fixes(n)?;
                lossy_e[axis] = r.bools(n + 1)?;
                lossy_h[axis] = r.bools(n)?;
            }
            Some(Box::new(Splits {
                exy,
                exz,
                eyz,
                eyx,
                ezx,
                ezy,
                hxy,
                hxz,
                hyz,
                hyx,
                hzx,
                hzy,
                ca_e,
                cb_e,
                ca_h,
                cb_h,
                lossy_e,
                lossy_h,
            }))
        };
        let materials = if flags & STATE_MATERIALS == 0 {
            None
        } else {
            let mut mc = MaterialCoeffs {
                e_active: Default::default(),
                e_ca: Default::default(),
                e_cb: Default::default(),
                e_eps: Default::default(),
                e_sigma: Default::default(),
                h_active: Default::default(),
                h_cb: Default::default(),
                h_mu: Default::default(),
            };
            for (axis, &len) in e_len.iter().enumerate() {
                mc.e_active[axis] = r.bools(len)?;
                mc.e_ca[axis] = r.fixes(len)?;
                mc.e_cb[axis] = r.fixes(len)?;
                mc.e_eps[axis] = r.fixes(len)?;
                mc.e_sigma[axis] = r.fixes(len)?;
            }
            for (axis, &len) in h_len.iter().enumerate() {
                mc.h_active[axis] = r.bools(len)?;
                mc.h_cb[axis] = r.fixes(len)?;
                mc.h_mu[axis] = r.fixes(len)?;
            }
            Some(Box::new(mc))
        };
        let extra = bytes.len() - r.at;
        if extra != 0 {
            return Err(YeeStateError::Trailing { extra });
        }
        Ok(Self {
            nx,
            ny,
            nz,
            courant,
            fields: Fields::new(Arrays {
                ex,
                ey,
                ez,
                hx,
                hy,
                hz,
                absorber,
            }),
            sources,
            materials,
        })
    }
}

/// The 3-D Courant limit `1/√3 = 0.577350269…`, as a [`Fix128`].
///
/// A lattice is stable when its Courant number does not exceed this. The 2-D
/// limit (`1/√2`) and the 1-D limit (`1`) are looser, so a solver that has to
/// work in three dimensions uses this one.
#[must_use]
pub fn cfl_limit_3d() -> Fix128 {
    Fix128::ONE / Fix128::from_int(3).sqrt()
}

// ---------------------------------------------------------------------------
// World participant
// ---------------------------------------------------------------------------

/// Snapshot tag of [`YeeGridParticipant`]: the ASCII code `YEEG`, big endian.
pub const YEE_GRID_PARTICIPANT_KIND: ParticipantKind =
    ParticipantKind::new(u32::from_be_bytes(*b"YEEG"));

/// Observation channel of [`YeeGridParticipant`]: the lattice clock, in world
/// seconds (`steps · step`).
pub const YEE_GRID_OBS_TIME: u32 = 0;

/// Observation channel of [`YeeGridParticipant`]: how many lattice steps it
/// has taken since it was built.
pub const YEE_GRID_OBS_STEPS: u32 = 1;

/// Observation channel of [`YeeGridParticipant`]: the largest absolute field
/// sample after the last substep it ran ([`YeeGrid::max_abs_field`]).
pub const YEE_GRID_OBS_MAX_FIELD: u32 = 2;

/// Payload layout version written by [`YeeGridParticipant`].
const YEE_GRID_PARTICIPANT_STATE_VERSION: u32 = 1;

/// Bytes before the lattice state in a [`YeeGridParticipant`] payload:
/// version, digest, clock, step count.
const YEE_GRID_PARTICIPANT_HEADER: usize = 4 + 8 + 16 + 8;

/// Why a [`YeeGridParticipant`] could not be built.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum YeeParticipantError {
    /// The world time of one lattice step is zero or negative.
    NonPositiveStep,
}

impl fmt::Display for YeeParticipantError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NonPositiveStep => {
                f.write_str("the world time of one lattice step must be positive")
            }
        }
    }
}

#[cfg(feature = "std")]
impl std::error::Error for YeeParticipantError {}

/// A [`YeeGrid`] that advances inside the world's substep loop, on its own
/// fixed step ([`StepRule::Fixed`]).
///
/// Its digest holds the dimensions, the Courant number and the step, not the materials, the
/// absorber or the sources: a snapshot of a lattice with other glass is accepted and brings
/// that glass along. [`crate::wave_field::WaveFieldParticipant`] refuses one.
///
/// # MODEL
///
/// - **Equations**: the source-free (or current-driven) Maxwell curl
///   equations on the lattice, exactly as [`YeeGrid::step`] marches them; this
///   type adds no physics, it only schedules the steps.
/// - **Units**: the lattice stays in normalised units (`c = Δx = 1`, one step
///   is `S` light-cell times, see the module header). `step` is the **world
///   time of one lattice step**, the caller's boundary conversion
///   `Δt = S·Δx/c` in the world's time unit. The participant converts nothing
///   else: fields are read and written in lattice units.
/// - **Scheduling**: [`Participant::step_rule`] is `StepRule::Fixed(step)`, so
///   the world refuses any substep `h` that is not `n·step` for an integer
///   `n ≥ 1` (`StepError::Rule`, nothing runs, the world is unchanged) and
///   otherwise calls this participant once per substep; the participant takes
///   `n` lattice steps. `k` world substeps therefore advance the lattice by
///   exactly `k·n` steps of [`YeeGrid::step`]: the field equals, bit for bit,
///   the one a caller gets by calling `step` `k·n` times directly.
/// - **Coupling**: none. The field does not read or push the world's bodies
///   and declares no ports (a Lorentz force on bodies is a later resident).
/// - **Conservation and range**: as [`YeeGrid`] — lossless PEC lattices under
///   the CFL limit keep a bounded discrete energy; the participant does not
///   check the Courant number again (the lattice was built with it).
/// - **Verification**: `tests/analytic_yee_grid_participant.rs` — the 4×4
///   PEC cavity mode `m = n = 2` at `S = 1/2` returns to its initial lattice
///   every 6 steps (`2cos(ωΔt) = 2 − S²λ = 1`), compared with the continuum
///   resonance `f = (c/2)√((m/a)² + (n/b)²)` as the exact rational
///   `T²f² = 9/8`; world path equal to direct stepping bit for bit; a
///   substep that `step` does not divide refused with the world unchanged;
///   snapshot, branch and resume equal to an unbroken run.
///
/// # Determinism
///
/// All arithmetic is [`Fix128`] inside [`YeeGrid::step`]; the participant
/// adds only integer step counts and one clock addition per substep. The same
/// lattice, `step` and substep sequence give the same bits on every platform.
///
/// # Snapshot payload
///
/// Little endian: `version: u32` (1), `digest: u64`, the clock as a
/// [`Fix128`] (`hi: i64`, `lo: u64`), the step count (`u64`), then the
/// lattice's own state ([`YeeGrid::write_state`]). The digest is FNV-1a 64
/// over the lattice dimensions, its Courant number and `step`;
/// [`Participant::check_state`] refuses a payload too short for the header
/// ([`StateError::Length`]), of another version or digest, or whose lattice
/// state does not read back or has other dimensions or Courant number
/// ([`StateError::InvalidValue`]).
#[derive(Clone, Debug)]
pub struct YeeGridParticipant {
    grid: YeeGrid,
    step: Fix128,
    digest: u64,
    time: Fix128,
    steps: u64,
}

impl YeeGridParticipant {
    /// The participant for `grid`, one lattice step lasting `step` world
    /// seconds, with its clock at zero.
    ///
    /// # Errors
    ///
    /// [`YeeParticipantError::NonPositiveStep`] when `step ≤ 0`.
    pub fn new(grid: YeeGrid, step: Fix128) -> Result<Self, YeeParticipantError> {
        if step <= Fix128::ZERO {
            return Err(YeeParticipantError::NonPositiveStep);
        }
        let digest = yee_participant_digest(&grid, step);
        Ok(Self {
            grid,
            step,
            digest,
            time: Fix128::ZERO,
            steps: 0,
        })
    }

    /// The lattice it advances.
    #[must_use]
    pub fn grid(&self) -> &YeeGrid {
        &self.grid
    }

    /// The world time of one lattice step.
    #[must_use]
    pub fn step(&self) -> Fix128 {
        self.step
    }

    /// The lattice clock (world seconds).
    #[must_use]
    pub fn time(&self) -> Fix128 {
        self.time
    }

    /// Lattice steps taken since it was built.
    #[must_use]
    pub fn steps(&self) -> u64 {
        self.steps
    }
}

fn yee_participant_digest(grid: &YeeGrid, step: Fix128) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    let mut eat = |bytes: &[u8]| {
        for &b in bytes {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
    };
    for n in [grid.nx, grid.ny, grid.nz] {
        eat(&(n as u64).to_le_bytes());
    }
    for f in [grid.courant, step] {
        eat(&f.hi.to_le_bytes());
        eat(&f.lo.to_le_bytes());
    }
    h
}

fn yee_u64_at(bytes: &[u8], at: usize) -> u64 {
    let mut b = [0u8; 8];
    b.copy_from_slice(&bytes[at..at + 8]);
    u64::from_le_bytes(b)
}

impl Participant for YeeGridParticipant {
    fn kind(&self) -> ParticipantKind {
        YEE_GRID_PARTICIPANT_KIND
    }

    fn step_rule(&self) -> StepRule {
        StepRule::Fixed(self.step)
    }

    fn substep(&mut self, _ctx: &mut SubstepCtx<'_>, h: Fix128) -> Result<(), ParticipantFault> {
        // The world checks the rule at the head of every step; this repeats it
        // so a direct caller cannot advance by a width the rule does not allow.
        // Everything is worked out before the lattice moves.
        let n = StepRule::Fixed(self.step)
            .steps_per_substep(h)
            .map_err(|_| ParticipantFault::InvalidState)?;
        let time = self
            .time
            .checked_add(h)
            .ok_or(ParticipantFault::OutOfRange)?;
        let steps = self
            .steps
            .checked_add(n)
            .ok_or(ParticipantFault::OutOfRange)?;
        for _ in 0..n {
            self.grid.step();
        }
        self.time = time;
        self.steps = steps;
        Ok(())
    }

    fn observe(&self, out: &mut ObservationSink) {
        out.push(YEE_GRID_OBS_TIME, self.time);
        out.push(YEE_GRID_OBS_STEPS, Fix128::from_int(self.steps as i64));
        out.push(YEE_GRID_OBS_MAX_FIELD, self.grid.max_abs_field());
    }

    fn write_state(&self, out: &mut Vec<u8>) {
        out.extend_from_slice(&YEE_GRID_PARTICIPANT_STATE_VERSION.to_le_bytes());
        out.extend_from_slice(&self.digest.to_le_bytes());
        out.extend_from_slice(&self.time.hi.to_le_bytes());
        out.extend_from_slice(&self.time.lo.to_le_bytes());
        out.extend_from_slice(&self.steps.to_le_bytes());
        self.grid.write_state(out);
    }

    fn check_state(&self, bytes: &[u8]) -> Result<(), StateError> {
        if bytes.len() < YEE_GRID_PARTICIPANT_HEADER {
            return Err(StateError::Length {
                expected: YEE_GRID_PARTICIPANT_HEADER,
                found: bytes.len(),
            });
        }
        let mut version = [0u8; 4];
        version.copy_from_slice(&bytes[0..4]);
        if u32::from_le_bytes(version) != YEE_GRID_PARTICIPANT_STATE_VERSION
            || yee_u64_at(bytes, 4) != self.digest
        {
            return Err(StateError::InvalidValue);
        }
        let grid = YeeGrid::read_state(&bytes[YEE_GRID_PARTICIPANT_HEADER..])
            .map_err(|_| StateError::InvalidValue)?;
        if yee_participant_digest(&grid, self.step) != self.digest {
            return Err(StateError::InvalidValue);
        }
        Ok(())
    }

    fn read_state(&mut self, bytes: &[u8]) {
        // `check_state` accepted these bytes, so the lattice reads back.
        if let Ok(grid) = YeeGrid::read_state(&bytes[YEE_GRID_PARTICIPANT_HEADER..]) {
            self.grid = grid;
            self.time = Fix128 {
                hi: yee_u64_at(bytes, 12) as i64,
                lo: yee_u64_at(bytes, 20),
            };
            self.steps = yee_u64_at(bytes, 28);
        }
    }
}

#[cfg(test)]
mod state_header_tests {
    use super::*;

    /// The header holds the edge lengths as `u64` right after the version,
    /// and a lattice read back from the bytes has the same edges.
    #[test]
    fn write_state_puts_the_edges_after_the_version() {
        let g = YeeGrid::new(3, 4, 5, Fix128::from_ratio(1, 2));
        let mut out = Vec::new();
        g.write_state(&mut out);
        assert_eq!(&out[0..4], &YEE_STATE_VERSION.to_le_bytes());
        for (i, n) in [3u64, 4, 5].into_iter().enumerate() {
            assert_eq!(&out[4 + 8 * i..12 + 8 * i], &n.to_le_bytes());
        }
        let back = YeeGrid::read_state(&out).expect("read back");
        assert_eq!((back.nx, back.ny, back.nz), (3, 4, 5));
    }
}

#[cfg(test)]
#[path = "../tests/lib/maxwell_flat_loop.rs"]
mod flat_loop_tests;
