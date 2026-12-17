//! 2D material point method for soft solids (the mochi): particles carry mass, velocity, an
//! affine velocity and the deformation gradient; a regular grid of nodes carries the momentum
//! and the stress force each step.
//!
//! The method is the moving least squares material point method (MLS-MPM, Hu et al. 2018,
//! "A moving least squares material point method with displacement discontinuity and
//! two-way rigid body coupling", ACM TOG 37(4)) with quadratic B-spline weights and the
//! affine particle-in-cell transfer (APIC, Jiang et al. 2015), in plane strain, in `Q64.64`
//! throughout, so a run is bit for bit the same on every machine.
//!
//! # MODEL
//!
//! - **Equations.** Momentum balance of a continuum, `ρ Dv/Dt = ∇·σ + ρ g`, discretised by
//!   MLS-MPM. Particle to grid: `m_i = Σ_p w_ip m_p`, `(m v)_i = Σ_p w_ip (m_p v_p + Δt f_p + A_p
//!   (x_i − x_p))` (`f_p` the external force on the particle, [`Mpm2d::step_with_loads`], 0 in
//!   [`Mpm2d::step`]). An elastic foundation (Winkler backing, [`Mpm2d::foundation_loads`]):
//!   `f_p = A⁰_p (κ (a_p − x_p) − c v_p)`, `κ` N/m⁴, `c` N·s/m⁴, anchor `a_p`, damping ratio of
//!   the whole body `ζ = c / (2 √(κ ρ))`; a hand's patch ([`Mpm2d::particles_within`] a fixed
//!   radius, [`Mpm2d::shared_loads`]) shares its force `F` by rest area, `f_p = F A⁰_p / Σ A⁰`,
//!   adding up to `F` exactly; under a uniform load `ρ g` the body
//!   settles by `u = ρ g / κ` as a whole, and anchors `X_p − ρ g / κ` hold it at `X_p`. In the
//!   transfer `A_p = m_p C_p − Δt A⁰_p (4 / Δx²) τ_p` (`A⁰_p` the particle's rest
//!   area, `τ = P Fᵀ` the Kirchhoff stress). Grid: `v_i = (m v)_i / m_i + Δt g`, then the
//!   ground, then the walls ([`Mpm2d::set_walls`], `wall_rule`): a node at distance `d` from a
//!   wall within the shell (`d < 1.5 Δx`, the stencil's reach), with unit normal `n` out of it
//!   and `v·n < b`, `b = −max(d, 0)/Δt`, gets `v ← b n + max(0, 1 − μ (b − v·n) / |v_t|) v_t`,
//!   `v_t = v − (v·n) n`: a node may close its distance to the wall within one step and no
//!   faster, and the impulse along the wall is at most `μ` times the one removed off it
//!   (Coulomb). In or on the wall `b = 0` (the part into the wall is removed). The bound is
//!   continuous in `d`, so the field's rounding at a node on the wall's surface moves the rule by
//!   `ε/Δt` in speed and never a node (Catto's speculative contacts; it replaces the level-set
//!   rule of Stomakhin et al. 2013 applied at the nodes in the wall only, which moved the wall
//!   by a node row when a node on the surface read `+ε`). Grid to particle: `v_p = Σ_i w_ip v_i`, `C_p = (4 / Δx²) Σ_i w_ip v_i (x_i −
//!   x_p)ᵀ`, `x_p += Δt v_p`, `F_p ← (I + Δt C_p) F_p`. Weights: quadratic B-splines,
//!   `w(f) = ½(1.5 − f)², ¾ − (f − 1)², ½(f − ½)²` per axis. Material: fixed co-rotated,
//!   `P = 2μ (F − R) + λ (J − 1) J F⁻ᵀ`, energy density `μ |F − R|² + λ (J − 1)² / 2`, `R` the
//!   rotation of the polar decomposition; or compressible neo-Hookean, `P = μ (F − F⁻ᵀ) + λ
//!   ln J F⁻ᵀ`, energy density `μ (tr FᵀF − 2) / 2 − μ ln J + λ (ln J)² / 2` ([`Mpm2dModel`]);
//!   `μ = E / (2 (1 + ν))`, `λ = E ν / ((1 + ν)(1 − 2ν))`. Viscoelastic (one Maxwell branch,
//!   [`Maxwell`]): `τ = R ((1 − g) τ̂ + g ĥ) Rᵀ` with `τ̂ = Rᵀ τ_e R` the elastic Kirchhoff
//!   stress in the unrotated frame and `ĥ + T dĥ/dt = T dτ̂/dt`, integrated by
//!   `ĥ ← e^(−Δt/T) ĥ + (1 − e^(−Δt/T)) (T / Δt) (τ̂ − τ̂_last)` (exact for `τ̂` linear over
//!   the step); under a held load the material creeps like the standard linear solid,
//!   relaxed modulus `E (1 − g)`, creep time `T / (1 − g)`.
//!   Fluid ([`Mpm2dModel::Fluid`]): after each step `F ← √J I` (only the area change is
//!   kept) and `τ = K (J − 1) J I`, `K = λ + μ`. Yield ([`VonMises`], on the fixed co-rotated
//!   or neo-Hookean law): with `F = R S` and `S`'s eigenvalues `σ1 ≥ σ2`, after each step a
//!   particle with `σ1 > σ2 e^k`, `k = τ_Y / μ`, has its eigenvalues pulled to
//!   `√J e^(±k/2)` on the same eigenvectors (the Hencky shear `μ (ln σ1 − ln σ2)` capped at
//!   `τ_Y`, the uniaxial stress at `2 τ_Y`; `J` kept; no plastic part stored; a yielding particle
//!   whose `det S` rounds to `≤ 0` is reported inverted).
//!   Implicit ([`Mpm2d::step_implicit`], backward Euler): the grid velocities `v` minimise the
//!   incremental potential `Σ_i ½ m_i |v_i − v*_i|² + Σ_p (A⁰_p k ψ(F_p(v)) + Δt K_p : C_p(v))`,
//!   `v*` the grid velocity without the stress (momentum, gravity, loads), `F_p(v) = (I + Δt
//!   C_p(v)) F_p`, `C_p(v)` the APIC matrix the grid to particle transfer builds from `v`; with
//!   a Maxwell branch `k = 1 − g + g γ` and `K_p` the branch's held stress (rotated with the
//!   start rotation, the one approximation). Solved by Newton iterations: the direction by the
//!   conjugate gradient with the exact Hessian (each particle's `∂P/∂F` along the direction by
//!   a central difference) and the Jacobi preconditioner, falling back to the isotropic
//!   linear stiffness where the curvature is not positive; a backtracking line search on the
//!   potential (near convergence, a full step that lowers the residual); the ground's nodes as
//!   a contact set (held at `v_y = 0` while pressed, released when the potential pulls them
//!   up). It stops when the residual's mass-weighted RMS velocity is at most the tolerance
//!   ([`ImplicitSolve`]); then the explicit step's grid to particle transfer.
//! - **Units.** SI: m, s, kg, Pa; plane strain, so masses, momenta and energies are per metre
//!   of depth (kg/m, kg/s, J/m).
//! - **Conservation.** Mass is carried by the particles and conserved exactly. Linear momentum
//!   and the APIC angular momentum `Σ m (x × v) + m (Δx² / 4)(C₁₀ − C₀₁)` are conserved by the
//!   transfers and the internal stress in exact arithmetic; in `Q64.64` the grid's division of
//!   momentum by mass floors, and the drift stays within a rounding budget (measured 1e-15
//!   kg/s per metre after 48 steps of a 64-particle blob). Energy is not conserved: symplectic
//!   Euler's energy oscillates within a period and APIC dissipates (measured on the column:
//!   above the start by 3.6e-5 of it in the first period only, then about 3e-5 of it lost per
//!   period); the ground removes the downward velocity of the nodes on it.
//! - **Range.** Explicit: stable for a step below the cell crossing time of the elastic wave
//!   (`Δt < Δx / c`, the oracles use a third of it). Every particle's 3×3 stencil must lie in
//!   the grid ([`Mpm2dError::OutOfGrid`], the step does nothing); a step that would make
//!   `det F ≤ 0` is refused ([`Mpm2dError::Inverted`]); a refused step changes nothing. 2D plane strain only; `0 ≤ ν < 0.5`.
//!   Implicit: stable for any step; it damps the modes the step does not resolve (backward
//!   Euler's amplitude factor `1 / √(1 + (ωΔt)²)` per step), so a step of a frame settles a
//!   soft body quasi-statically; it converges at first order to the explicit run as the step
//!   shrinks. A solve that does not reach the tolerance is refused
//!   ([`Mpm2dError::NotConverged`]). The implicit step refuses a world with walls
//!   ([`Mpm2dError::Invalid`], `"implicit: walls"`, nothing changed): the walls are in the
//!   explicit step only. Cost (measured, a 0.91 m square block, E 2e6 Pa,
//!   Jacobi preconditioner): about 10 times the explicit step's per frame at cells 0.02 and
//!   0.04 m (`examples/mpm2d_step_cost.rs`, the 0.02 m cells with `--full`).
//! - **Approximations.** Plane strain (no out-of-plane strain). The fixed co-rotated model
//!   is linear elasticity under rotation at small strain and its own large-strain law beyond
//!   it. One material per world. The ground is frictionless and only stops downward motion
//!   (no adhesion). Walls ([`Mpm2d::set_walls`]) are a signed distance field sampled on the
//!   nodes (their distances and normals kept): the wall's surface is resolved to a cell, a body
//!   rests up to a cell off it, a particle's centre can still go up to a cell past a 90° corner
//!   (the nodes either side of the corner's bisector carry one face's normal each; the particle
//!   step that reads the field at the particle is not built), and friction acts through the
//!   nodes in and near the wall (Coulomb with one coefficient, static and
//!   kinetic alike; [`wall_rule`]); the backward Euler step refuses a world with walls. The yield
//!   is perfectly plastic (no hardening) on the Hencky strain, `τ_Y / μ ≥ 2⁻²⁴`, not with a
//!   Maxwell branch, not in the backward Euler step; the fluid has no viscosity and no
//!   Maxwell branch, not in the backward Euler step, and its particle pressures are layered
//!   (half-cell bins alternate by up to about 500 Pa in the hydrostatic oracle) though the
//!   nodes' balance holds. The viscosity is one Maxwell
//!   branch that relaxes shear and volume alike (Poisson's ratio stays fixed); several
//!   branches (a Prony series) are not offered. The energy reported for a viscoelastic
//!   material leaves out the branch's stored part. Contact between two bodies of particles is
//!   the grid's (they stick where their stencils overlap).
//! - **Validation.** `tests/analytic_mpm2d.rs::a_free_blob_falls_on_the_discrete_parabola::a_spinning_free_blob_keeps_its_momenta::a_column_settles_by_the_plane_strain_bar_value::a_column_oscillates_with_the_quarter_wave_period::the_energy_of_the_column_never_grows::two_runs_end_in_the_same_state::invalid_worlds_are_refused::a_refused_step_changes_nothing::a_seeded_disk_has_the_disk_area::a_restored_snapshot_replays_bit_for_bit::a_viscoelastic_column_creeps_like_the_standard_linear_solid::a_zero_fraction_branch_is_the_elastic_material::a_force_on_some_particles_moves_the_centre_of_mass_by_newtons_law::no_loads_is_the_plain_step::a_load_on_no_particle_is_refused::a_uniform_load_on_a_foundation_moves_the_body_by_load_over_stiffness::anchors_at_the_hanging_equilibrium_hold_the_body_at_rest::foundation_anchors_must_match_the_particles::a_damped_foundation_decays_by_the_logarithmic_decrement::a_patch_takes_the_particles_within_its_radius::a_shared_force_adds_up_to_the_force_exactly`, `tests/analytic_mpm2d_implicit.rs::a_free_blob_falls_on_the_discrete_parabola::a_column_at_frame_steps_settles_by_the_plane_strain_bar_value::backward_euler_does_not_create_energy::the_implicit_run_approaches_the_explicit_one_as_the_step_shrinks::a_viscoelastic_column_at_frame_steps_creeps_like_the_standard_linear_solid::a_spinning_free_blob_keeps_its_momentum_within_the_tolerance::implicit_runs_are_deterministic_and_replay_from_a_snapshot::a_solve_that_cannot_converge_is_refused_and_changes_nothing`, `tests/analytic_mpm2d_mass.rs::every_step_keeps_each_particle_mass_and_the_total_exactly`, `tests/analytic_mpm2d_walls.rs::a_flat_frictionless_wall_is_the_ground::a_block_rests_on_a_flat_wall_without_drift::a_block_below_the_friction_angle_holds::a_block_above_the_friction_angle_slides_by_coulomb::friction_is_read_from_the_walls::no_particle_passes_a_wall_and_the_block_leaves_it::invalid_walls_are_refused_and_change_nothing::the_walls_are_part_of_the_state::walls_from_a_field_with_walls_are_refused_without_clearance::the_wall_rule_moves_by_the_field_change_in_one_step::a_body_resting_two_cells_off_a_wall_steps_as_without_it::a_body_thrown_at_a_wall_is_not_slowed_before_it_is_near::a_particle_faster_than_the_shell_per_step_is_refused_and_changes_nothing::friction_takes_mu_times_the_removed_normal_speed::a_block_pulled_into_a_corner_just_inside_the_node_lines_stays_within_its_ratchet::the_step_reports_its_fastest_particle_and_the_reach::the_step_reports_the_fastest_particle_not_a_node`ρ g H² (1 − ν²) / (2 E)`; its first axial period within 5 % of `4 H / c`; each
//!   period's largest energy at most the previous one's; two runs give the same digest;
//!   invalid worlds refused; a refused step leaves every particle as it was; a seeded disk has the disk's area; a snapshot restored mid-run replays bit for bit; the viscoelastic column's settlement within 5 % of `δ∞ (1 − g e^(−t/τc))` at four times; a branch of fraction 0 is bit for bit the elastic material; a force on part of a free blob gives the momentum `n Δt F` and the centre of mass `c0 + Δt² (F / M) n (n + 1) / 2` to 1e-12, loads on one particle add; no loads is the plain step bit for bit; a load on no particle is refused; a body on a foundation under gravity settles by `ρ g / κ` on average over four periods of `√(κ / ρ)` within 2 %, unstrained; anchors at the hanging equilibrium hold it within 1e-9 m; anchors not one a particle are refused; with damping, the free decay's logarithmic decrement is `2π ζ / √(1 − ζ²)` within 3 %; a patch takes exactly the particles within its radius; a shared force's parts are in proportion to area and add up to the force bit for bit); each particle keeps the mass `ρ A⁰` it was added with, and the total stays `ρ Σ A⁰` bit for bit, through explicit, loaded, viscoelastic and implicit steps, a restored snapshot and a refused step.
//!   Walls (in order): a flat wall with `μ = 0` gives the particles of the `ground` run bit
//!   for bit over 600 steps; a block on a flat wall with friction keeps its place sideways
//!   within the rounding budget; on a slope of 20° with `μ = 0.5` a settled block creeps less
//!   than the shear column's wobble; on a slope of 33° the settled acceleration is
//!   `g (sin θ − μ cos θ)` for `μ = 0.5`, `0.25`, `0`, read as the second difference of the
//!   travel at three times `h = 0.05 s` apart. The bound is derived, not fitted: the block (height
//!   `H`, on a base up to a cell `Δx` off the wall) is a shear column under `ρ g sin θ` and a
//!   bar under `ρ g cos θ`, whose centre of mass sits `ρ g sin θ (H + Δx)² / (3 G)` along the
//!   wall and `ρ g cos θ (H + Δx)² / (3 M)` along the normal from the rigid place at rest
//!   (`G` the shear modulus, `M = λ + 2 G`); a load put on at once swings to twice that; a
//!   sample is off the rigid travel by at most `w = 2 ρ g (H + Δx)² (sin θ / G + μ cos θ / M) / 3`
//!   (the normal part counts `μ` times: the friction impulse is `μ` times the normal one), and
//!   the second difference sums four samples, so `|a − g (sin θ − μ cos θ)| ≤ 4 w / h²`
//!   (0.37 to 0.45 m/s² in the oracle's scene; measured 0.05 to 0.08 m/s² under Coulomb's value); a block thrown at a wall at
//!   1 m/s has no particle deeper than `1.5 Δx` in it and leaves it no faster than it came;
//!   a negative friction, a zero normal and the implicit step on walls are refused, and so are
//!   walls from a field with walls and no positive clearance, before any node and between two
//!   nodes, read at reach 0 (the world unchanged); the walls
//!   are in the digest and a restored snapshot replays bit for bit; walls moved by `±1e-7 m`
//!   give, after one step from the same state, velocities within `2 (1 + μ) e / Δt` and
//!   positions within `Δt` times that (the rule's continuity; derived, measured 2.4e-4 against
//!   9.4e-4 m/s); a body at rest 2 Δx off a wall and a body thrown at one at 1 m/s while it is
//!   more than 1.6 Δx away step bit for bit as without walls. Corners
//!   (`tests/analytic_mpm2d_wall_corner.rs`, `runtime:` tests of the weekly ignored-tests job,
//!   not counted here): a body driven round a bent
//!   pipe stays within 1.5 Δx of the walls it feels at every step, with the felt walls 0.5, 1
//!   and 2 cells behind the pipe's, at Δx and Δx/2, each under its measured ratchet.
//!   Fluid and yield (`tests/analytic_mpm2d_plastic.rs::below_the_yield_the_plastic_material_is_the_elastic_one::above_the_yield_a_column_slumps_below_the_static_bound::a_sheared_fluid_block_keeps_shearing_and_never_returns::a_fluid_column_in_a_box_has_the_hydrostatic_pressure::invalid_yields_are_refused::the_implicit_step_refuses_the_yield_and_the_fluid_and_changes_nothing::the_yield_and_the_fluid_are_in_the_digest_and_replay_from_a_snapshot::a_yielding_and_a_fluid_run_end_in_the_pinned_states`,
//!   in order): below the yield the particles are the elastic ones bit for bit and the column
//!   settles by the bar value within 5 %; above it a column slumps below the static bound
//!   `4 τ_Y / (ρ g)` plus a cell (and, a heuristic floor, stays above `0.1 H`), every step's
//!   stretch ratio at most `e^k (1 + 2⁻³⁸)`; a fluid block in a simple shear flow stays on the
//!   free path to 1e-12 m and keeps `F = √J I` bit for bit, an elastic one turns back; a fluid
//!   column's ground force acts within the cell below the ground (the nodes' balance
//!   `Σ p J A⁰ = M g ȳ + Σ m y a − y_g F`) and its two-cell pressure bins are within 500 Pa of
//!   `ρ g (h − y)`; refusals change nothing; the yield and the fluid are in the digest and
//!   replay. The clamp alone
//!   (`a_yielding_stretch_is_pulled_to_the_yield_ratio_keeping_j_and_the_axes`,
//!   `a_non_yielding_or_isotropic_f_is_returned_untouched`, `the_uniaxial_yield_falls_at_the_cap`,
//!   `the_fluid_stress_is_the_bulk_pressure_at_large_area_changes`,
//!   `a_yielding_s_without_a_positive_determinant_is_refused`): the ratio `e^k`, `J` and the axes against
//!   an f64 closed-form singular value decomposition (uniaxial, shear, rotated, `a = d`, a tiny
//!   off-diagonal, `J → 0`), a non-yielding or isotropic `F` untouched, the uniaxial yield at
//!   `σ1/σ2 = e^k` and the stress difference capped at `2 τ_Y` past it, a yielding `S` with
//!   `a d − b² ≤ 0` refused; the fluid's stress `K (J − 1) J` at `J = 0.5, 1.5`; the states of a
//!   yielding slump and a fluid column after 300 steps pinned by digest.
//! - **Tiers.** L0 only.
//!

use crate::math::Fix128;

mod implicit;
pub use implicit::{ImplicitReport, ImplicitSolve};

#[cfg(not(feature = "std"))]
use alloc::vec;
#[cfg(not(feature = "std"))]
use alloc::vec::Vec;

/// A 2D vector `[x, y]`
pub type V2 = [Fix128; 2];
/// A 2×2 matrix, row major: `m[r][c]`
pub type M2 = [[Fix128; 2]; 2];

/// The grid and the step.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Mpm2dConfig {
    /// The position of node `(0, 0)`, m
    pub origin: V2,
    /// The node spacing, m
    pub cell: Fix128,
    /// Nodes along x and y
    pub nodes: [usize; 2],
    /// Gravity, m/s²
    pub gravity: V2,
    /// The step, s
    pub dt: Fix128,
    /// A frictionless ground at this height, m: the nodes at or below it cannot move down
    pub ground: Option<Fix128>,
}

/// The hyperelastic law of a material.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum Mpm2dModel {
    /// Fixed co-rotated: `P = 2μ (F − R) + λ (J − 1) J F⁻ᵀ`, energy density
    /// `μ |F − R|² + λ (J − 1)² / 2`
    #[default]
    FixedCorotated,
    /// Compressible neo-Hookean (plane strain): `P = μ (F − F⁻ᵀ) + λ ln J F⁻ᵀ`, energy density
    /// `μ (tr FᵀF − 2) / 2 − μ ln J + λ (ln J)² / 2`
    NeoHookean,
    /// A fluid: the deformation keeps only its area change (`F ← √J I` after each step, so
    /// the material forgets its shape) and the stress is the pressure `τ = K (J − 1) J I`,
    /// `K = λ + μ` the plane strain bulk modulus
    Fluid,
}

/// A yield on the shape (von Mises on the Hencky strain, 2D). With `F = R S` (`R` the
/// rotation of the polar decomposition, `S` symmetric) and `σ1 ≥ σ2` the eigenvalues of `S`,
/// the largest shear of the Hencky Kirchhoff stress is `q = μ (ln σ1 − ln σ2)`; where a step
/// leaves `q > τ_Y` the eigenvalues are pulled to `√J e^(±k/2)`, `k = τ_Y / μ`, keeping `J`
/// and the eigenvectors. The largest in-plane principal stress difference (the uniaxial
/// stress) is so capped at `2 τ_Y`. Only the clamped `F` is kept (no plastic part is stored).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct VonMises {
    /// The shear yield stress `τ_Y`, Pa, with `τ_Y / μ ≥ 2⁻²⁴`
    pub yield_stress: Fix128,
}

impl VonMises {
    /// A yield at the shear stress `yield_stress`, Pa (checked when the world is made).
    #[must_use]
    pub const fn new(yield_stress: Fix128) -> Self {
        Self { yield_stress }
    }
}

/// One Maxwell branch of a viscoelastic material: the stress is
/// `(1 − fraction) τ_e + fraction h`, where `τ_e` is the elastic Kirchhoff stress of the
/// current deformation and `h` relaxes towards it, `ḣ + h / relaxation_time = τ̇_e`. Under a
/// held deformation the stress relaxes from `τ_e` to `(1 − fraction) τ_e` with the time
/// constant `relaxation_time`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Maxwell {
    /// The part of the instantaneous stiffness that relaxes, in `[0, 1)`
    pub fraction: Fix128,
    /// The relaxation time, s, `> 0`
    pub relaxation_time: Fix128,
}

/// An isotropic elastic material. Made with [`Mpm2dMaterial::new`] (elastic) and the
/// `with_*` methods (a Maxwell branch, a yield); the values are checked when the world is made.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct Mpm2dMaterial {
    /// Young's modulus, Pa
    pub youngs: Fix128,
    /// Poisson's ratio, in `[0, 0.5)`
    pub poisson: Fix128,
    /// Density, kg/m³ (per unit thickness: masses are kg per metre of depth)
    pub density: Fix128,
    /// The hyperelastic law
    pub model: Mpm2dModel,
    /// A Maxwell branch (viscoelastic), or none (elastic)
    pub maxwell: Option<Maxwell>,
    /// A yield on the shape (plastic), or none
    pub plastic: Option<VonMises>,
}

impl Mpm2dMaterial {
    /// An elastic material: no Maxwell branch, no yield.
    #[must_use]
    pub const fn new(youngs: Fix128, poisson: Fix128, density: Fix128, model: Mpm2dModel) -> Self {
        Self {
            youngs,
            poisson,
            density,
            model,
            maxwell: None,
            plastic: None,
        }
    }

    /// The material with the Maxwell branch `maxwell` (or none).
    #[must_use]
    pub const fn with_maxwell(self, maxwell: Option<Maxwell>) -> Self {
        Self { maxwell, ..self }
    }

    /// The material with the yield `plastic` (or none).
    #[must_use]
    pub const fn with_plastic(self, plastic: Option<VonMises>) -> Self {
        Self { plastic, ..self }
    }
}

/// One material point.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MpmParticle2 {
    /// Position, m
    pub x: V2,
    /// Velocity, m/s
    pub v: V2,
    /// Affine velocity (the APIC matrix), 1/s
    pub c: M2,
    /// Deformation gradient
    pub f: M2,
    /// Mass per metre of depth, kg/m
    pub mass: Fix128,
    /// Area at rest, m²
    pub area0: Fix128,
    /// The Maxwell branch's stress in the particle's unrotated frame (`Rᵀ h R`), Pa
    pub branch: M2,
    /// The elastic Kirchhoff stress of the last step in the unrotated frame, Pa
    pub branch_ref: M2,
}

/// Why a world cannot be made or stepped.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub enum Mpm2dError {
    /// A configuration or material value out of its range (the field named)
    Invalid(&'static str),
    /// A particle's 3×3 stencil leaves the grid
    OutOfGrid {
        /// The particle index
        particle: usize,
    },
    /// A particle's deformation gradient has `det F <= 0` (a step would invert it, or a snapshot
    /// holds one)
    Inverted {
        /// The particle index
        particle: usize,
    },
    /// The implicit step's solve did not reach its tolerance ([`ImplicitSolve`])
    NotConverged {
        /// The Newton iterations it ran
        newton: u32,
    },
    /// [`Mpm2d::set_walls_from_sdf`] read a field with walls whose clearance is not positive
    /// (it reads the field at each node, reach 0)
    WalledField(crate::sdf_collider::WalledFieldRefusal),
    /// A particle would move farther than the walls' shell is wide in one step
    /// (`|v_p| > 1.5 Δx / Δt`, [`Mpm2d::cfl_reach`]): it could cross the shell, where the walls'
    /// rule acts, without a step inside it. Checked for every particle after the grid to
    /// particle transfer and before any particle is written (the world is unchanged), with or
    /// without walls. A sufficient condition for the shell: a particle that starts outside it
    /// ends outside the wall; one already inside it relies on the walls' rule at its nodes. A
    /// fast node that moves no particle that fast (a light node at the edge of the particles'
    /// support) is not refused: it moves each particle only by its weight
    CflExceeded {
        /// The particle's index
        particle: usize,
    },
    /// [`Mpm2d::restore`] read a snapshot whose format version it does not read: an unknown
    /// version, or an older one whose walls hold no node distances (2 and 4)
    SnapshotVersion {
        /// The version the snapshot names
        found: u16,
        /// The versions this build reads
        readable: &'static [u16],
    },
}

/// A 2D MPM world: one material, its particles and the grid.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Mpm2d {
    config: Mpm2dConfig,
    material: Mpm2dMaterial,
    particles: Vec<MpmParticle2>,
    walls: Option<Walls>,
    /// `(e^k, e^(k/2), e^(−k/2))` of the yield, `k = τ_Y / μ`
    yield_bounds: Option<(Fix128, Fix128, Fix128)>,
    /// prototype: each particle's contact impulses of the last step, normal and tangential
    contact: Vec<V2>,
    /// prototype: the walls' field itself, read at the particles (the corner rule)
    field: Option<WallField>,
}

/// prototype: a field of walls kept with the world; two are equal when they are the same one
#[derive(Clone)]
struct WallField(std::sync::Arc<dyn Fn(V2) -> (Fix128, V2) + Send + Sync>);
impl core::fmt::Debug for WallField {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result { f.write_str("WallField") }
}
impl PartialEq for WallField {
    fn eq(&self, other: &Self) -> bool { std::sync::Arc::ptr_eq(&self.0, &other.0) }
}
impl Eq for WallField {}

/// The walls on the grid: Coulomb's coefficient and, per node (`i * ny + j`), the field's
/// distance there (m, negative in the wall) and the wall's unit normal out of the wall where the
/// node is within the shell (distance below [`WALL_SHELL`] cells), `[0, 0]` beyond it.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Walls {
    friction: Fix128,
    normals: Vec<V2>,
    distances: Vec<Fix128>,
}

/// The shell of the walls, in cells: a node nearer the wall than this keeps a normal and the
/// wall rule. It is the reach of the quadratic B-spline stencil, so every node a particle
/// beside the wall reads is ruled.
pub const WALL_SHELL: (i64, i64) = (3, 2);

/// The largest squared particle speed of `particles`, and the first particle faster than
/// `reach` (`|v|² > reach²`: a particle at exactly the reach moves exactly the shell's width and
/// is allowed)
fn fastest_particle(particles: &[MpmParticle2], reach: Fix128) -> (Fix128, Option<usize>) {
    let reach_sq = reach * reach;
    let mut fastest_sq = Fix128::ZERO;
    for (k, p) in particles.iter().enumerate() {
        let speed_sq = p.v[0] * p.v[0] + p.v[1] * p.v[1];
        if exceeds_reach(speed_sq, reach_sq) {
            return (fastest_sq.max(speed_sq), Some(k));
        }
        fastest_sq = fastest_sq.max(speed_sq);
    }
    (fastest_sq, None)
}

/// Whether a squared speed is over the squared reach (strict: equal is allowed)
fn exceeds_reach(speed_sq: Fix128, reach_sq: Fix128) -> bool {
    speed_sq > reach_sq
}

/// The wall rule on one node's velocity ([`Mpm2d::set_walls`]), at a node at distance `d`
/// from the wall (negative in it) with the step `dt`: the normal speed may not go below
/// `−max(d, 0)/dt` (a node may close its distance to the wall within one step, not more), the
/// part below that bound is removed, and the part along the wall loses `μ` times what was
/// removed, down to rest. In or on the wall (`d <= 0`) the bound is 0: the part into the wall
/// is removed. The bound is continuous in `d`, so the field's rounding at a node on the wall's
/// surface moves the rule by `ε/dt` in speed, not by a node.
fn wall_rule(v: V2, n: V2, d: Fix128, dt: Fix128, friction: Fix128) -> V2 {
    let vn = v[0] * n[0] + v[1] * n[1];
    let bound = if d > Fix128::ZERO {
        -(d / dt)
    } else {
        Fix128::ZERO
    };
    if vn >= bound {
        return v;
    }
    let removed = bound - vn;
    let t = [v[0] - vn * n[0], v[1] - vn * n[1]];
    let t = if friction == Fix128::ZERO {
        t
    } else {
        let speed = (t[0] * t[0] + t[1] * t[1]).sqrt();
        let cut = friction * removed;
        if speed <= cut {
            [Fix128::ZERO; 2]
        } else {
            let keep = (speed - cut) / speed;
            [t[0] * keep, t[1] * keep]
        }
    };
    if bound == Fix128::ZERO {
        t
    } else {
        [t[0] + bound * n[0], t[1] + bound * n[1]]
    }
}

/// The 3×3 quadratic B-spline stencil of one particle: the lower-left node and the weights
/// along each axis.
struct Stencil {
    base: [usize; 2],
    /// the particle's position in cell units from `base`, in `[0.5, 1.5)`
    frac: V2,
    w: [[Fix128; 3]; 2],
}

impl Stencil {
    fn new(cfg: &Mpm2dConfig, inv_dx: Fix128, x: V2) -> Option<Self> {
        let half = Fix128::from_ratio(1, 2);
        let mut base = [0usize; 2];
        let mut frac = [Fix128::ZERO; 2];
        let mut w = [[Fix128::ZERO; 3]; 2];
        for k in 0..2 {
            let g = (x[k] - cfg.origin[k]) * inv_dx;
            let b = (g - half).hi;
            if b < 0 || (b as u64).checked_add(3)? > cfg.nodes[k] as u64 {
                return None;
            }
            base[k] = b as usize;
            let f = g - Fix128::from_int(b);
            frac[k] = f;
            let a = Fix128::from_ratio(3, 2) - f;
            let m = f - Fix128::ONE;
            let c = f - half;
            w[k] = [half * a * a, Fix128::from_ratio(3, 4) - m * m, half * c * c];
        }
        Some(Self { base, frac, w })
    }

    /// node `(base + (a, b))` minus the particle, m
    fn dpos(&self, cfg: &Mpm2dConfig, a: usize, b: usize) -> V2 {
        [
            (Fix128::from_int(a as i64) - self.frac[0]) * cfg.cell,
            (Fix128::from_int(b as i64) - self.frac[1]) * cfg.cell,
        ]
    }
}

fn mul(a: M2, b: M2) -> M2 {
    let mut m = [[Fix128::ZERO; 2]; 2];
    for i in 0..2 {
        for j in 0..2 {
            m[i][j] = a[i][0] * b[0][j] + a[i][1] * b[1][j];
        }
    }
    m
}

fn det(f: M2) -> Fix128 {
    f[0][0] * f[1][1] - f[0][1] * f[1][0]
}

/// The rotation of the polar decomposition `F = R S` of a 2×2 `F` with `det F > 0`:
/// `R = [[c, −s], [s, c]]`, `(c, s) = (F₀₀ + F₁₁, F₁₀ − F₀₁) / |…|`.
fn rotation(f: M2) -> M2 {
    let c = f[0][0] + f[1][1];
    let s = f[1][0] - f[0][1];
    let n = (c * c + s * s).sqrt();
    if n == Fix128::ZERO {
        return identity();
    }
    let (c, s) = (c / n, s / n);
    [[c, -s], [s, c]]
}

/// The von Mises yield on `F` ([`VonMises`]): `F = R S`, `S = Rᵀ F` read as the symmetric
/// `[[a, b], [b, d]]` (`b` the mean of its two off-diagonals), its eigenvalues `σ1,2 = m ± r/2`
/// with `m = (a + d)/2` and `r = √((a − d)² + 4 b²)` (no ratio of entries, so nothing grows
/// when `b` is small). It yields where `σ1 > σ2 e^k`; then `σ1' = √J e^(k/2)`,
/// `σ2' = √J e^(−k/2)` with `√J = √(det S)`, and `S' = c0 I + c1 (S − m I)`,
/// `c0 = (σ1' + σ2')/2`, `c1 = (σ1' − σ2')/r` (`S − m I` has the eigenvalues `±r/2`, so `S'`
/// has `σ1', σ2'` on the same eigenvectors and `det S' = J`); `F' = R S'`. A non-yielding `F`
/// (`r = 0` included) is returned untouched. `None`: a yielding `F` whose `det S`
/// (`a d − b²`) rounds to `≤ 0` (`J → 0`); the step reports the particle inverted.
fn yield_clamp(f: M2, bounds: (Fix128, Fix128, Fix128)) -> Option<M2> {
    let r = rotation(f);
    let rt = [[r[0][0], r[1][0]], [r[0][1], r[1][1]]];
    let s = mul(rt, f);
    let b = (s[0][1] + s[1][0]) / Fix128::from_int(2);
    match clamp_symmetric(s[0][0], b, s[1][1], bounds)? {
        Some(sp) => Some(mul(r, sp)),
        None => Some(f),
    }
}

/// The clamp on the symmetric `S = [[a, b], [b, d]]`: `Some(None)` = not yielding (left as
/// it is), `Some(Some(S'))` = pulled to the yield, `None` = yielding with `a d − b² ≤ 0`.
fn clamp_symmetric(
    a: Fix128,
    b: Fix128,
    d: Fix128,
    (ek, eh, emh): (Fix128, Fix128, Fix128),
) -> Option<Option<M2>> {
    let two = Fix128::from_int(2);
    let ad = a - d;
    let rr = (ad * ad + Fix128::from_int(4) * b * b).sqrt();
    if rr == Fix128::ZERO {
        return Some(None);
    }
    let m = (a + d) / two;
    let (s1, s2) = (m + rr / two, m - rr / two);
    if s1 <= s2 * ek {
        return Some(None);
    }
    let j = a * d - b * b;
    if j <= Fix128::ZERO {
        return None;
    }
    let sj = j.sqrt();
    let (n1, n2) = (sj * eh, sj * emh);
    let c0 = (n1 + n2) / two;
    let c1 = (n1 - n2) / rr;
    Some(Some([
        [c0 + c1 * (a - m), c1 * b],
        [c1 * b, c0 + c1 * (d - m)],
    ]))
}

/// The Kirchhoff stress `τ = P Fᵀ` of `model` (`J F⁻ᵀ` is the cofactor matrix of `F`).
/// Neo-Hookean: `τ = μ (F Fᵀ − I) + λ ln J I`.
fn kirchhoff(model: Mpm2dModel, f: M2, mu: Fix128, lambda: Fix128) -> M2 {
    let j = det(f);
    if model == Mpm2dModel::Fluid {
        let p = (lambda + mu) * (j - Fix128::ONE) * j;
        return [[p, Fix128::ZERO], [Fix128::ZERO, p]];
    }
    if model == Mpm2dModel::NeoHookean {
        let ft = [[f[0][0], f[1][0]], [f[0][1], f[1][1]]];
        let b = mul(f, ft);
        let l = lambda * j.ln();
        return [
            [mu * (b[0][0] - Fix128::ONE) + l, mu * b[0][1]],
            [mu * b[1][0], mu * (b[1][1] - Fix128::ONE) + l],
        ];
    }
    let r = rotation(f);
    let cof = [[f[1][1], -f[1][0]], [-f[0][1], f[0][0]]];
    let two_mu = Fix128::from_int(2) * mu;
    let l = lambda * (j - Fix128::ONE);
    let mut p = [[Fix128::ZERO; 2]; 2];
    for i in 0..2 {
        for k in 0..2 {
            p[i][k] = two_mu * (f[i][k] - r[i][k]) + l * cof[i][k];
        }
    }
    let ft = [[f[0][0], f[1][0]], [f[0][1], f[1][1]]];
    mul(p, ft)
}

const fn identity() -> M2 {
    [[Fix128::ONE, Fix128::ZERO], [Fix128::ZERO, Fix128::ONE]]
}

impl Mpm2d {
    /// A world with no particle. Refused: a cell or step `<= 0`, fewer than 3 nodes along an
    /// axis, `E <= 0`, `ν` outside `[0, 0.5)`, density `<= 0`.
    pub fn new(config: Mpm2dConfig, material: Mpm2dMaterial) -> Result<Self, Mpm2dError> {
        if config.cell <= Fix128::ZERO {
            return Err(Mpm2dError::Invalid("cell"));
        }
        if config.dt <= Fix128::ZERO {
            return Err(Mpm2dError::Invalid("dt"));
        }
        if config.nodes[0] < 3 || config.nodes[1] < 3 {
            return Err(Mpm2dError::Invalid("nodes"));
        }
        if material.youngs <= Fix128::ZERO {
            return Err(Mpm2dError::Invalid("youngs"));
        }
        if material.poisson < Fix128::ZERO || material.poisson >= Fix128::from_ratio(1, 2) {
            return Err(Mpm2dError::Invalid("poisson"));
        }
        if material.density <= Fix128::ZERO {
            return Err(Mpm2dError::Invalid("density"));
        }
        if let Some(m) = material.maxwell {
            if m.fraction < Fix128::ZERO || m.fraction >= Fix128::ONE {
                return Err(Mpm2dError::Invalid("maxwell.fraction"));
            }
            if m.relaxation_time <= Fix128::ZERO {
                return Err(Mpm2dError::Invalid("maxwell.relaxation_time"));
            }
        }
        if material.model == Mpm2dModel::Fluid && material.maxwell.is_some() {
            return Err(Mpm2dError::Invalid("fluid: maxwell"));
        }
        let yield_bounds = match material.plastic {
            None => None,
            Some(vm) => {
                if material.maxwell.is_some() {
                    return Err(Mpm2dError::Invalid("plastic: maxwell"));
                }
                if material.model == Mpm2dModel::Fluid {
                    return Err(Mpm2dError::Invalid("plastic: fluid"));
                }
                let mu = material.youngs / (Fix128::from_int(2) * (Fix128::ONE + material.poisson));
                let k = vm.yield_stress / mu;
                // the floor 2⁻²⁴: the clamp divides by r ≥ (e^k − 1) σ2, so a smaller k would
                // lift the rounding past the documented bound
                if k < Fix128::from_ratio(1, 1 << 24) {
                    return Err(Mpm2dError::Invalid("plastic.yield_stress"));
                }
                let half = k / Fix128::from_int(2);
                Some((k.exp(), half.exp(), (-half).exp()))
            }
        };
        Ok(Self {
            config,
            material,
            particles: Vec::new(),
            walls: None,
            contact: Vec::new(),
            field: None,
            yield_bounds,
        })
    }

    /// Walls from a signed distance field: `field(x)` gives the distance from `x` to the wall's
    /// surface (m, negative inside the wall) and the surface's normal out of the wall (any
    /// length; only its direction is read). The field is sampled once, on the grid's nodes; a
    /// node in or on the wall (`distance <= 0`) keeps the unit normal. Each step, after gravity
    /// and the ground, such a node's velocity `v` with `v·n < 0` loses its part into the wall,
    /// and its part along the wall loses `friction · |v·n|` of speed, down to rest (Coulomb,
    /// `friction` the coefficient `μ >= 0`; no adhesion: a node moving out of the wall is
    /// free). Walls replace the walls set before; they are part of the snapshot and the digest.
    ///
    /// # Errors
    ///
    /// [`Mpm2dError::Invalid`] for a negative `friction` or a zero normal at a node in the
    /// wall; the world is then unchanged.
    pub fn set_walls<F: Fn(V2) -> (Fix128, V2)>(
        &mut self,
        field: F,
        friction: Fix128,
    ) -> Result<(), Mpm2dError> {
        if friction < Fix128::ZERO {
            return Err(Mpm2dError::Invalid("walls: friction"));
        }
        let cfg = &self.config;
        let (nx, ny) = (cfg.nodes[0], cfg.nodes[1]);
        let shell = cfg.cell * Fix128::from_ratio(WALL_SHELL.0, WALL_SHELL.1);
        let mut normals = Vec::with_capacity(nx * ny);
        let mut distances = Vec::with_capacity(nx * ny);
        for i in 0..nx {
            for j in 0..ny {
                let x = [
                    cfg.origin[0] + cfg.cell * Fix128::from_int(i as i64),
                    cfg.origin[1] + cfg.cell * Fix128::from_int(j as i64),
                ];
                let (distance, n) = field(x);
                distances.push(distance);
                if distance >= shell {
                    normals.push([Fix128::ZERO; 2]);
                    continue;
                }
                let len = (n[0] * n[0] + n[1] * n[1]).sqrt();
                if len == Fix128::ZERO {
                    return Err(Mpm2dError::Invalid("walls: normal"));
                }
                normals.push([n[0] / len, n[1] / len]);
            }
        }
        self.walls = Some(Walls {
            friction,
            normals,
            distances,
        });
        // impulses of other walls say nothing about these
        self.contact = Vec::new();
        self.field = None;
        Ok(())
    }

    /// [`Self::set_walls`] from a 3D signed distance field cut by the plane `z = 0`: the
    /// distance at `(x, y, 0)` and the in-plane part of the normal there. The field answers in
    /// `f32`; the walls kept are the `Q64.64` values of its answers at the nodes, so two
    /// machines agree on the walls when the field's `f32` answers agree (the digest tells).
    ///
    /// The field is read at each node on its own (reach 0, unit scale): a field with walls is
    /// read only while its clearance is positive. The walls and clearance are checked before the
    /// first node and again before each node, as the field answers then (a field answers through
    /// `&self` and may change its walls between two reads).
    ///
    /// # Errors
    ///
    /// As [`Self::set_walls`]; a normal with no in-plane part at a node in the wall is a zero
    /// normal. [`Mpm2dError::WalledField`] with the refusal of the first check that fails (a
    /// field with walls and no positive clearance); the world is then unchanged.
    #[cfg(feature = "std")]
    pub fn set_walls_from_sdf<Q: crate::sdf_collider::SdfQuery + ?Sized>(
        &mut self,
        sdf: &Q,
        friction: Fix128,
    ) -> Result<(), Mpm2dError> {
        let token =
            crate::sdf_collider::checked_reach(sdf, 1.0, 0.0).map_err(Mpm2dError::WalledField)?;
        // the first refusal is kept and no node after it is read (it answers as free); the walls
        // set before are put back
        let refused = core::cell::Cell::new(None);
        let kept = self.walls.clone();
        let set = self.set_walls(
            |x: V2| {
                if refused.get().is_none() {
                    refused.set(token.read(sdf, 1.0, 0.0).err());
                }
                if refused.get().is_some() {
                    return (Fix128::ONE, [Fix128::ZERO; 2]);
                }
                let (px, py) = (x[0].to_f32(), x[1].to_f32());
                let n = sdf.query_normal(px, py, 0.0);
                // the distance is a read of its own: checked again
                refused.set(token.read(sdf, 1.0, 0.0).err());
                if refused.get().is_some() {
                    return (Fix128::ONE, [Fix128::ZERO; 2]);
                }
                (
                    Fix128::from_f32(sdf.query_distance(px, py, 0.0)),
                    [Fix128::from_f32(n.0), Fix128::from_f32(n.1)],
                )
            },
            friction,
        );
        match (set, refused.get()) {
            (Ok(()), Some(refusal)) => {
                self.walls = kept;
                Err(Mpm2dError::WalledField(refusal))
            }
            (set, _) => set,
        }
    }

    /// Removes the walls ([`Self::set_walls`]).
    pub fn clear_walls(&mut self) {
        self.walls = None;
        self.contact = Vec::new();
        self.field = None;
    }

    /// Coulomb's coefficient of the walls, or `None` without walls
    #[must_use]
    pub fn wall_friction(&self) -> Option<Fix128> {
        self.walls.as_ref().map(|w| w.friction)
    }

    /// The configuration
    #[must_use]
    pub const fn config(&self) -> &Mpm2dConfig {
        &self.config
    }

    /// The material
    #[must_use]
    pub const fn material(&self) -> &Mpm2dMaterial {
        &self.material
    }

    /// The particles, in the order they were added
    #[must_use]
    pub fn particles(&self) -> &[MpmParticle2] {
        &self.particles
    }

    #[doc(hidden)]
    #[allow(missing_docs)]
    pub fn zz_move(&mut self, k: usize, x: V2, v: V2) { self.particles[k].x = x; self.particles[k].v = v; }
    #[doc(hidden)]
    #[allow(missing_docs)]
    pub fn zz_field<F: Fn(V2) -> (Fix128, V2) + Send + Sync + 'static>(&mut self, f: F) { self.field = Some(WallField(std::sync::Arc::new(f))); }
    #[doc(hidden)]
    #[allow(missing_docs)]
    pub fn zz_contact(&self) -> &[V2] { &self.contact }
    #[doc(hidden)]
    #[allow(missing_docs)]
    pub fn zz_set(&mut self, k: usize, f: M2, c: M2) { self.particles[k].f = f; self.particles[k].c = c; }
    /// Add a particle at rest shape (`F = I`, `C = 0`) of area `area0` at `x` moving at `v`;
    /// its mass is `density × area0`. Returns its index.
    pub fn add_particle(&mut self, x: V2, v: V2, area0: Fix128) -> usize {
        self.particles.push(MpmParticle2 {
            x,
            v,
            c: [[Fix128::ZERO; 2]; 2],
            f: identity(),
            mass: self.material.density * area0,
            area0,
            branch: [[Fix128::ZERO; 2]; 2],
            branch_ref: [[Fix128::ZERO; 2]; 2],
        });
        self.particles.len() - 1
    }

    /// Seed `per_axis × per_axis` particles in every cell whose sample points lie inside the
    /// signed distance `sdf` (negative inside), at rest; returns the number added.
    pub fn seed<F: Fn(V2) -> Fix128>(&mut self, sdf: F, per_axis: usize) -> usize {
        if per_axis == 0 {
            return 0;
        }
        let k = Fix128::from_int(per_axis as i64);
        let h = self.config.cell / k;
        let area = h * h;
        let before = self.particles.len();
        for i in 0..self.config.nodes[0] - 1 {
            for j in 0..self.config.nodes[1] - 1 {
                for a in 0..per_axis {
                    for b in 0..per_axis {
                        let x = [
                            self.config.origin[0]
                                + self.config.cell * Fix128::from_int(i as i64)
                                + h * Fix128::from_int(a as i64)
                                + h / Fix128::from_int(2),
                            self.config.origin[1]
                                + self.config.cell * Fix128::from_int(j as i64)
                                + h * Fix128::from_int(b as i64)
                                + h / Fix128::from_int(2),
                        ];
                        if sdf(x) < Fix128::ZERO {
                            self.add_particle(x, [Fix128::ZERO; 2], area);
                        }
                    }
                }
            }
        }
        self.particles.len() - before
    }

    /// Advance one step of [`Mpm2dConfig::dt`]: particle to grid (mass, APIC momentum, MLS
    /// stress force), grid update (gravity, ground), grid to particle (velocity, affine
    /// velocity, position, deformation gradient).
    pub fn step(&mut self) -> Result<(), Mpm2dError> {
        self.step_with_loads(&[])
    }

    /// The particles within `radius` of `centre` (a hand's contact patch), by index: the patch is a
    /// fixed physical size, so what it holds does not depend on the grid's cell.
    #[must_use]
    pub fn particles_within(&self, centre: V2, radius: Fix128) -> Vec<usize> {
        let r2 = radius * radius;
        self.particles
            .iter()
            .enumerate()
            .filter(|(_, p)| {
                let (dx, dy) = (p.x[0] - centre[0], p.x[1] - centre[1]);
                dx * dx + dy * dy <= r2
            })
            .map(|(i, _)| i)
            .collect()
    }

    /// A force (N per metre of depth) shared over particles in proportion to their rest areas,
    /// as loads for [`Self::step_with_loads`]: a hand pulling on a patch. The parts add up to the
    /// force exactly (the last takes what the rounding of the others left), so the total applied
    /// is the hand's force at any resolution.
    ///
    /// # Errors
    ///
    /// [`Mpm2dError::Invalid`] for no particles, a particle that is not there, or no area.
    pub fn shared_loads(
        &self,
        particles: &[usize],
        force: V2,
    ) -> Result<Vec<(usize, V2)>, Mpm2dError> {
        let Some((&last, rest)) = particles.split_last() else {
            return Err(Mpm2dError::Invalid("shared: no particles"));
        };
        let mut area = Fix128::ZERO;
        for &i in particles {
            area = area
                + self
                    .particles
                    .get(i)
                    .ok_or(Mpm2dError::Invalid("shared: no such particle"))?
                    .area0;
        }
        if area <= Fix128::ZERO {
            return Err(Mpm2dError::Invalid("shared: no area"));
        }
        let mut loads = Vec::with_capacity(particles.len());
        let mut given = [Fix128::ZERO; 2];
        for &i in rest {
            let share = self.particles[i].area0 / area;
            let part = [force[0] * share, force[1] * share];
            given = [given[0] + part[0], given[1] + part[1]];
            loads.push((i, part));
        }
        loads.push((last, [force[0] - given[0], force[1] - given[1]]));
        Ok(loads)
    }

    /// The forces of an elastic foundation (a Winkler backing) on every particle: the backing
    /// pulls each particle toward its anchor and resists its motion, `A⁰ (κ (a − x) − c v)` (N per
    /// metre of depth), `κ` the foundation's stiffness per volume, N/m⁴, `c` its damping per
    /// volume, N·s/m⁴ (a viscous layer; 0 for none), `A⁰` the particle's rest area. The damping
    /// ratio of the body moving as a whole on it is `ζ = c / (2 √(κ ρ))`. Pass them to
    /// [`Self::step_with_loads`] (with any other loads). Under a uniform load `ρ g` the body
    /// settles by `ρ g / κ` as a whole; anchors set `ρ g / κ` against gravity from where the
    /// body rests carry its weight and hold it there.
    ///
    /// # Errors
    ///
    /// [`Mpm2dError::Invalid`] when there is not one anchor a particle, or `κ` or `c` is
    /// negative.
    pub fn foundation_loads(
        &self,
        anchors: &[V2],
        stiffness: Fix128,
        damping: Fix128,
    ) -> Result<Vec<(usize, V2)>, Mpm2dError> {
        if anchors.len() != self.particles.len() {
            return Err(Mpm2dError::Invalid("foundation: one anchor a particle"));
        }
        if stiffness < Fix128::ZERO {
            return Err(Mpm2dError::Invalid("foundation: stiffness"));
        }
        if damping < Fix128::ZERO {
            return Err(Mpm2dError::Invalid("foundation: damping"));
        }
        Ok(self
            .particles
            .iter()
            .zip(anchors)
            .enumerate()
            .map(|(k, (p, a))| {
                let (s, d) = (stiffness * p.area0, damping * p.area0);
                (
                    k,
                    [
                        s * (a[0] - p.x[0]) - d * p.v[0],
                        s * (a[1] - p.x[1]) - d * p.v[1],
                    ],
                )
            })
            .collect())
    }

    /// One step with external forces on particles: `(particle, force)`, N per metre of depth,
    /// held over the step. A load enters the grid with the particle's momentum (`Δt f` spread by
    /// the particle's weights), so a total force `F` changes the momentum by `Δt F` and the
    /// stress carries it through the body; several loads on one particle add. A load on a
    /// particle that is not there is refused ([`Mpm2dError::Invalid`]), and the step does
    /// nothing; otherwise as [`Self::step`].
    ///
    /// # Errors
    ///
    /// As [`Self::step`], and [`Mpm2dError::Invalid`] for a load on no particle.
    pub fn step_with_loads(&mut self, loads: &[(usize, V2)]) -> Result<(), Mpm2dError> {
        self.step_with_loads_fastest(loads).map(|_| ())
    }

    /// The speed a node may not exceed in a step (m/s): the walls' shell width over the step,
    /// `1.5 Δx / Δt` ([`WALL_SHELL`]); a faster node is refused with
    /// [`Mpm2dError::CflExceeded`].
    #[must_use]
    pub fn cfl_reach(&self) -> Fix128 {
        self.config.cell * Fix128::from_ratio(WALL_SHELL.0, WALL_SHELL.1) / self.config.dt
    }

    /// [`Self::step_with_loads`], returning the largest particle speed the step gives (m/s, after
    /// the grid to particle transfer: the speed the step's CFL refusal compares with
    /// [`Self::cfl_reach`]). A caller reads its margin from it; the
    /// world is the same as after [`Self::step_with_loads`] (nothing is kept).
    ///
    /// # Errors
    ///
    /// As [`Self::step_with_loads`].
    pub fn step_with_loads_fastest(&mut self, loads: &[(usize, V2)]) -> Result<Fix128, Mpm2dError> {
        let mut force = vec![[Fix128::ZERO; 2]; self.particles.len()];
        for &(k, f) in loads {
            let at = force
                .get_mut(k)
                .ok_or(Mpm2dError::Invalid("loads: no such particle"))?;
            at[0] = at[0] + f[0];
            at[1] = at[1] + f[1];
        }
        let cfg = self.config;
        let (nx, ny) = (cfg.nodes[0], cfg.nodes[1]);
        let inv_dx = Fix128::ONE / cfg.cell;
        let four_inv_dx2 = Fix128::from_int(4) * inv_dx * inv_dx;
        let (mu, lambda) = self.lame();
        let dt = cfg.dt;
        // the weights of the body's unstrained shape, taken where each particle was born (a scratch setting)
        let born = probe::born();
        // every particle's stencil first: a step either runs whole or not at all
        probe::lap(9);
        let mut stencils = Vec::with_capacity(self.particles.len());
        for (k, p) in self.particles.iter().enumerate() {
            let st =
                Stencil::new(&cfg, inv_dx, born.as_ref().map_or(p.x, |b| b[k])).ok_or(Mpm2dError::OutOfGrid { particle: k })?;
            stencils.push(st);
        }
        // particle to grid: mass, APIC momentum and the MLS stress force
        let mut gm = vec![Fix128::ZERO; nx * ny];
        let mut gv = vec![[Fix128::ZERO; 2]; nx * ny];
        // the grid's speed before any force, for the particles that keep a share of their own
        let own = Fix128::from_f64(probe::own());
        let count = own != Fix128::ZERO || probe::counting();
        let mut gold = vec![[Fix128::ZERO; 2]; if count { nx * ny } else { 0 }];
        let mode = probe::mode();
        let mut gmin = vec![Fix128::from_int(1000); nx * ny];
        // the Maxwell branch: h ← e^(−Δt/T) h + γ (τ̂ − τ̂_last), γ = (1 − e^(−Δt/T)) T / Δt
        // (exact for τ̂ linear in time over the step), in the unrotated frame
        let decay = self
            .material
            .maxwell
            .filter(|m| m.fraction > Fix128::ZERO)
            .map(|m| ((-(dt / m.relaxation_time)).exp(), m));
        let mut branches = Vec::with_capacity(self.particles.len());
        for ((p, st), load) in self.particles.iter().zip(&stencils).zip(&force) {
            let mut tau = kirchhoff(self.material.model, p.f, mu, lambda);
            if let Some((e, m)) = decay {
                let r = rotation(p.f);
                let rt = [[r[0][0], r[1][0]], [r[0][1], r[1][1]]];
                let hat = mul(mul(rt, tau), r);
                let gamma = (Fix128::ONE - e) * m.relaxation_time / dt;
                let mut h = [[Fix128::ZERO; 2]; 2];
                let mut mix = [[Fix128::ZERO; 2]; 2];
                for i in 0..2 {
                    for k in 0..2 {
                        h[i][k] = e * p.branch[i][k] + gamma * (hat[i][k] - p.branch_ref[i][k]);
                        mix[i][k] = (Fix128::ONE - m.fraction) * hat[i][k] + m.fraction * h[i][k];
                    }
                }
                tau = mul(mul(r, mix), rt);
                branches.push((h, hat));
            } else {
                branches.push((p.branch, p.branch_ref));
            }
            if probe::visc() > 0.0 {
                let e = Fix128::from_f64(probe::visc());
                let tr = lambda * (p.c[0][0] + p.c[1][1]);
                for i in 0..2 { for k in 0..2 { tau[i][k] = tau[i][k] + e * mu * (p.c[i][k] + p.c[k][i]); } tau[i][i] = tau[i][i] + e * tr; }
            }
            if born.is_some() {
                // the first Piola-Kirchhoff stress, tau F^-T, works on the unstrained shape's slopes
                let (f, j) = (p.f, det(p.f));
                let it = [[f[1][1] / j, -(f[1][0] / j)], [-(f[0][1] / j), f[0][0] / j]];
                tau = mul(tau, it);
            }
            // without the affine part a particle brings its speed alone to the grid (a scratch setting)
            let pc = if probe::plain() { [[Fix128::ZERO; 2]; 2] } else { p.c };
            // affine = −dt · area0 · 4/Δx² · τ + m C
            let s = -(dt * p.area0 * four_inv_dx2);
            let aff = [
                [
                    s * tau[0][0] + p.mass * pc[0][0],
                    s * tau[0][1] + p.mass * pc[0][1],
                ],
                [
                    s * tau[1][0] + p.mass * pc[1][0],
                    s * tau[1][1] + p.mass * pc[1][1],
                ],
            ];
            // the particle's momentum and the impulse of its load over the step
            let mv = [
                p.mass * p.v[0] + dt * load[0],
                p.mass * p.v[1] + dt * load[1],
            ];
            for a in 0..3 {
                for b in 0..3 {
                    let w = st.w[0][a] * st.w[1][b];
                    let d = st.dpos(&cfg, a, b);
                    let idx = (st.base[0] + a) * ny + st.base[1] + b;
                    gm[idx] = gm[idx] + w * p.mass;
                    if count { for r in 0..2 { gold[idx][r] = gold[idx][r] + w * p.mass * (p.v[r] + pc[r][0] * d[0] + pc[r][1] * d[1]); } }
                    if mode == 3 { if let Some(walls) = &self.walls {
                        let (dp, _) = particle_wall(st, walls, ny);
                        if dp < gmin[idx] { gmin[idx] = dp; }
                    } }
                    gv[idx][0] = gv[idx][0] + w * (mv[0] + aff[0][0] * d[0] + aff[0][1] * d[1]);
                    gv[idx][1] = gv[idx][1] + w * (mv[1] + aff[1][0] * d[0] + aff[1][1] * d[1]);
                }
            }
        }
        probe::lap(0);
        // grid: momentum to velocity, gravity, the ground, the walls
        for i in 0..nx {
            for j in 0..ny {
                let idx = i * ny + j;
                if gm[idx] == Fix128::ZERO {
                    continue;
                }
                let mut v = [gv[idx][0] / gm[idx], gv[idx][1] / gm[idx]];
                v[0] = v[0] + dt * cfg.gravity[0];
                v[1] = v[1] + dt * cfg.gravity[1];
                if let Some(g) = cfg.ground {
                    let y = cfg.origin[1] + cfg.cell * Fix128::from_int(j as i64);
                    if y <= g && v[1] < Fix128::ZERO {
                        v[1] = Fix128::ZERO;
                    }
                }
                if let Some(walls) = &self.walls {
                    let n = walls.normals[idx];
                    if n != [Fix128::ZERO; 2] && mode != 5 && mode != 6 {
                        // the shell's outer edge is the rule's one discontinuity (a node just
                        // beyond it has no rule); the particles' CFL refusal below keeps a
                        // particle from crossing the shell's width in one step
                        v = wall_rule(v, n, if mode == 3 { gmin[idx] } else { walls.distances[idx] }, dt, walls.friction);
                    }
                }
                gv[idx] = v;
            }
        }
        probe::lap(1);
        let free = if probe::counting() { gv.clone() } else { Vec::new() };
        let (mut part, mut net) = ([0.0f64; 12], [0.0f64; 4]);
        let mut kinds: Vec<(bool, usize)> = Vec::new();
        let contact = match &self.walls { Some(walls) if mode == 5 => solve_contacts(&stencils, walls, &gm, &mut gv, ny, dt, cfg.cell, &self.contact),
            Some(walls) if mode == 6 => {
                let field = self.field.as_ref().ok_or(Mpm2dError::Invalid("walls: field"))?;
                solve_corners(&self.particles, &cfg, &stencils, walls, field, &gm, &mut gv, ny, dt, cfg.cell, &self.contact)?
            }
            _ => Vec::new() };
        probe::lap(6);
        let around: Vec<([f64; 2], bool, u32, bool)> = if probe::counting() {
            self.particles.iter().enumerate().filter_map(|(k, p)| {
                let on = contact.get(k).is_some_and(|c| c[0] > Fix128::ZERO);
                let age = probe::aged(k, on);
                (on || age < 3).then(|| (p.x.map(|z| z.to_f64()), on, age, probe::begins(k) > 1))
            }).collect()
        } else { Vec::new() };
        // grid to particle: velocity, affine velocity, position, deformation gradient
        let mut next = Vec::with_capacity(self.particles.len());
        for (k, ((p, st), &(branch, branch_ref))) in self
            .particles
            .iter()
            .zip(&stencils)
            .zip(&branches)
            .enumerate()
        {
            let mut v = [Fix128::ZERO; 2];
            let mut was = [Fix128::ZERO; 2];
            let mut b = [[Fix128::ZERO; 2]; 2];
            for a in 0..3 {
                for c in 0..3 {
                    if own != Fix128::ZERO {
                        let i = (st.base[0] + a) * ny + st.base[1] + c;
                        for r in 0..2 { was[r] = was[r] + st.w[0][a] * st.w[1][c] * gold[i][r] / gm[i]; }
                    }
                    let w = st.w[0][a] * st.w[1][c];
                    let d = st.dpos(&cfg, a, c);
                    let gvi = gv[(st.base[0] + a) * ny + st.base[1] + c];
                    v[0] = v[0] + w * gvi[0];
                    v[1] = v[1] + w * gvi[1];
                    for r in 0..2 {
                        for q in 0..2 {
                            b[r][q] = b[r][q] + w * gvi[r] * d[q];
                        }
                    }
                }
            }
            if probe::counting() {
                // of the grid's change of speed in this step, what the weights do not carry to the particle: by the contact (c), by the
                // forces (f) and the two together; near the wall or not; all of it, and what an affine part would carry besides
                let near = self.field.as_ref().is_some_and(|w| (w.0)(p.x).0 < Fix128::from_ratio(3, 2) * cfg.cell);
                let (mut q, mut m, mut a2) = ([0.0f64; 3], [[0.0f64; 2]; 2], [[[0.0f64; 2]; 2]; 2]);
                for a in 0..3 { for c in 0..3 {
                    let i = (st.base[0] + a) * ny + st.base[1] + c;
                    if gm[i] == Fix128::ZERO { continue; }
                    let (w, d) = ((st.w[0][a] * st.w[1][c]).to_f64(), st.dpos(&cfg, a, c).map(|z| z.to_f64()));
                    for r in 0..2 {
                        let dc = (gv[i][r] - free[i][r]).to_f64();
                        let df = (free[i][r] - gold[i][r] / gm[i]).to_f64();
                        q[0] += w * dc * dc; q[1] += w * df * df; q[2] += 2.0 * w * dc * df;
                        m[0][r] += w * dc; m[1][r] += w * df;
                        for e in 0..2 { a2[0][r][e] += w * dc * d[e]; a2[1][r][e] += w * df * d[e]; }
                    }
                } }
                let half = 0.5 * p.mass.to_f64();
                let at = if near { 0 } else { 6 };
                let aff = four_inv_dx2.to_f64();
                for r in 0..2 {
                    q[0] -= m[0][r] * m[0][r]; q[1] -= m[1][r] * m[1][r]; q[2] -= 2.0 * m[0][r] * m[1][r];
                }
                for k in 0..3 { part[at + k] += half * q[k]; }
                // the net of the three by the particle's own contact: begun within 3 steps, ended within 3, on for longer, off for longer
                // and by the contacts around it, closer than two cells: one begun within 3 steps, else one ended within 3, else some on, else none
                let at_k = p.x.map(|z| z.to_f64());
                let far = 2.0 * cfg.cell.to_f64();
                let (mut kind, mut fresh) = (3, (f64::INFINITY, false));
                for &(x, on, age, again) in &around {
                    if (x[0] - at_k[0]).abs() < far && (x[1] - at_k[1]).abs() < far {
                        kind = kind.min(if age < 3 { usize::from(!on) } else if on { 2 } else { 3 });
                        let d = (x[0] - at_k[0]).hypot(x[1] - at_k[1]);
                        if age < 3 && on && d < fresh.0 { fresh = (d, again); }
                    }
                }
                net[kind] += half * (q[0] + q[1] + q[2]);
                // 4: the nearest contact just begun had begun before
                kinds.push((near, if kind == 0 && fresh.1 { 4 } else { kind }));
                for r in 0..2 { for e in 0..2 {
                    part[at + 3] += half * aff * a2[0][r][e] * a2[0][r][e];
                    part[at + 4] += half * aff * a2[1][r][e] * a2[1][r][e];
                    part[at + 5] += half * aff * 2.0 * a2[0][r][e] * a2[1][r][e];
                } }
            }
            let c = [
                [four_inv_dx2 * b[0][0], four_inv_dx2 * b[0][1]],
                [four_inv_dx2 * b[1][0], four_inv_dx2 * b[1][1]],
            ];
            // F ← (I + dt C) F; an increment that inverts (det(I + dt C) ≤ 0) is refused here
            // as `Inverted`: every stored F has det F > 0 and det((I + dt C) F) = det(I + dt C)
            // det F, so the new F's determinant has the increment's sign
            let g = [
                [Fix128::ONE + dt * c[0][0], dt * c[0][1]],
                [dt * c[1][0], Fix128::ONE + dt * c[1][1]],
            ];
            let mut f = mul(g, p.f);
            if born.is_some() { for r in 0..2 { for q in 0..2 { f[r][q] = p.f[r][q] + dt * c[r][q]; } } }
            if det(f) <= Fix128::ZERO {
                return Err(Mpm2dError::Inverted { particle: k });
            }
            if self.material.model == Mpm2dModel::Fluid {
                let s = det(f).sqrt();
                f = [[s, Fix128::ZERO], [Fix128::ZERO, s]];
            } else if let Some(bounds) = self.yield_bounds {
                f = yield_clamp(f, bounds).ok_or(Mpm2dError::Inverted { particle: k })?;
            }
            next.push(MpmParticle2 {
                x: [p.x[0] + dt * v[0], p.x[1] + dt * v[1]],
                v: if own == Fix128::ZERO { v } else { [v[0] + own * (p.v[0] - was[0]), v[1] + own * (p.v[1] - was[1])] },
                c,
                f,
                branch,
                branch_ref,
                ..*p
            });
        }
        probe::lap(7);
        // the CFL bound on the particles, before any is written
        let (fastest_sq, too_fast) = fastest_particle(&next, self.cfl_reach());
        if let Some(k) = too_fast {
            return Err(Mpm2dError::CflExceeded { particle: k });
        }
        if !probe::quiet() {
            let (mut a, mut b) = ([0.0f64; 2], [0.0f64; 2]);
            for k in 0..nx * ny { for r in 0..2 { a[r] += gm[k].to_f64() * gv[k][r].to_f64(); } }
            for q in &next { for r in 0..2 { b[r] += q.mass.to_f64() * q.v[r].to_f64(); } }
            probe::mom((a[0] - b[0]).abs().max((a[1] - b[1]).abs()));
        }
        if probe::counting() { probe::counted(part); probe::netted(net); probe::sorted(kinds); }
        if probe::counting() {
            // the energy of the step in separate pieces (J/m): the particles' motion after less before, the grid's, what the weights do not
            // carry, the contact's work at the mean grid speed, all other forces' work at it, of that the loads and the weight, the same at the
            // way the particles went, the change of the elastic energy
            let half = |v: V2| 0.5 * (v[0].to_f64().powi(2) + v[1].to_f64().powi(2));
            let dot = |a: [f64; 2], b: [f64; 2]| a[0] * b[0] + a[1] * b[1];
            let mut e = [0.0f64; 8];
            e[0] = self.particles.iter().zip(&next).map(|(p, q)| p.mass.to_f64() * (half(q.v) - half(p.v))).sum();
            e[2] = part[..3].iter().sum::<f64>() + part[6..9].iter().sum::<f64>();
            let mut mid = vec![[0.0f64; 2]; nx * ny];
            for i in 0..nx * ny {
                if gm[i] == Fix128::ZERO { continue; }
                let m = gm[i].to_f64();
                let (a, f, b) = (gold[i].map(|z| (z / gm[i]).to_f64()), free[i].map(|z| z.to_f64()), gv[i].map(|z| z.to_f64()));
                mid[i] = [0.5 * (a[0] + b[0]), 0.5 * (a[1] + b[1])];
                e[1] += 0.5 * m * (dot(b, b) - dot(a, a));
                e[3] += m * dot([b[0] - f[0], b[1] - f[1]], mid[i]);
                e[4] += m * dot([f[0] - a[0], f[1] - a[1]], mid[i]);
                e[5] += m * dt.to_f64() * dot(cfg.gravity.map(|z| z.to_f64()), mid[i]);
            }
            for ((p, q), (st, l)) in self.particles.iter().zip(&next).zip(stencils.iter().zip(&force)) {
                let l = l.map(|z| z.to_f64());
                for a in 0..3 { for b in 0..3 {
                    e[5] += dt.to_f64() * (st.w[0][a] * st.w[1][b]).to_f64() * dot(l, mid[(st.base[0] + a) * ny + st.base[1] + b]);
                } }
                let way = [0, 1].map(|r| (q.x[r] - p.x[r]).to_f64());
                e[6] += dot([0, 1].map(|r| l[r] + p.mass.to_f64() * cfg.gravity[r].to_f64()), way);
            }
            let before = self.instantaneous_energy().to_f64();
            self.particles = next;
            e[7] = self.instantaneous_energy().to_f64() - before;
            probe::ledger(e);
        } else {
            self.particles = next;
        }
        self.contact = contact;
        Ok(fastest_sq.sqrt())
    }

    /// The Lamé parameters `(μ, λ)` of the material (plane strain: `λ = E ν / ((1 + ν)(1 − 2ν))`)
    fn lame(&self) -> (Fix128, Fix128) {
        let (e, nu) = (self.material.youngs, self.material.poisson);
        let mu = e / (Fix128::from_int(2) * (Fix128::ONE + nu));
        let lambda = e * nu / ((Fix128::ONE + nu) * (Fix128::ONE - Fix128::from_int(2) * nu));
        (mu, lambda)
    }

    /// Total mass, kg/m
    #[must_use]
    pub fn mass(&self) -> Fix128 {
        self.particles.iter().fold(Fix128::ZERO, |a, p| a + p.mass)
    }

    /// Total linear momentum, kg/s per metre of depth
    #[must_use]
    pub fn momentum(&self) -> V2 {
        self.particles.iter().fold([Fix128::ZERO; 2], |a, p| {
            [a[0] + p.mass * p.v[0], a[1] + p.mass * p.v[1]]
        })
    }

    /// Total angular momentum about the origin, kg·m²/s per metre of depth, including the
    /// affine part of APIC: `m (x × v) + m D (C₁₀ − C₀₁)` with `D = cell² / 4` for quadratic
    /// B-splines (the momentum the particle hands to the grid).
    #[must_use]
    pub fn angular_momentum(&self) -> Fix128 {
        let d = self.config.cell * self.config.cell / Fix128::from_int(4);
        self.particles.iter().fold(Fix128::ZERO, |a, p| {
            a + p.mass * (p.x[0] * p.v[1] - p.x[1] * p.v[0]) + p.mass * d * (p.c[1][0] - p.c[0][1])
        })
    }

    /// Kinetic energy, J per metre of depth
    #[must_use]
    pub fn kinetic_energy(&self) -> Fix128 {
        self.particles.iter().fold(Fix128::ZERO, |a, p| {
            a + p.mass * (p.v[0] * p.v[0] + p.v[1] * p.v[1]) / Fix128::from_int(2)
        })
    }

    /// Stored elastic energy, J per metre of depth. With a Maxwell branch of fraction `g`,
    /// the long-term part `(1 − g) ψ(F)` only: the branch's own stored energy is not counted.
    #[must_use]
    pub fn elastic_energy(&self) -> Fix128 {
        let full = self.instantaneous_energy();
        match self.material.maxwell {
            Some(m) if m.fraction > Fix128::ZERO => (Fix128::ONE - m.fraction) * full,
            _ => full,
        }
    }

    /// `Σ area0 ψ(F)` with the instantaneous moduli
    fn instantaneous_energy(&self) -> Fix128 {
        let (mu, lambda) = self.lame();
        let model = self.material.model;
        self.particles.iter().fold(Fix128::ZERO, |acc, p| {
            if model == Mpm2dModel::Fluid {
                let j1 = det(p.f) - Fix128::ONE;
                return acc + p.area0 * (lambda + mu) * j1 * j1 / Fix128::from_int(2);
            }
            if model == Mpm2dModel::NeoHookean {
                let tr = p.f[0][0] * p.f[0][0]
                    + p.f[0][1] * p.f[0][1]
                    + p.f[1][0] * p.f[1][0]
                    + p.f[1][1] * p.f[1][1];
                let lj = det(p.f).ln();
                let two = Fix128::from_int(2);
                return acc + p.area0 * (mu * (tr - two) / two - mu * lj + lambda * lj * lj / two);
            }
            let r = rotation(p.f);
            let mut dev = Fix128::ZERO;
            for (fr, rr) in p.f.iter().zip(&r) {
                for (&a, &b) in fr.iter().zip(rr) {
                    let d = a - b;
                    dev = dev + d * d;
                }
            }
            let j1 = det(p.f) - Fix128::ONE;
            acc + p.area0 * (mu * dev + lambda * j1 * j1 / Fix128::from_int(2))
        })
    }

    /// The first bytes of [`Mpm2d::snapshot`]. The layout (version 1; a world with walls writes
    /// version 2, the same with, between the particles and the tail, the walls' friction and two
    /// `Fix128` a node, the unit normal or zeros), little endian: magic `b"AMP2"`,
    /// version `u16`; twelve `Fix128` (`hi: i64`, `lo: u64`): origin x and y, cell, gravity x
    /// and y, dt, ground (0 when none), Young's modulus, Poisson's ratio, density, the Maxwell
    /// fraction and relaxation time (0 when none); per particle twenty-two `Fix128`: x, v,
    /// mass, area0, C, F, the branch stress and its reference (each row major); then the
    /// nodes along x and y (`u64` each), the ground flag (`u8`), the model tag (`u8`, 0 fixed
    /// co-rotated, 1 neo-Hookean, 2 fluid), the Maxwell flag (`u8`) and the particle count (`u64`).
    pub const SNAPSHOT_MAGIC: [u8; 4] = *b"AMP2";
    /// The snapshot format version
    pub const SNAPSHOT_VERSION: u16 = 1;
    /// The snapshot format version of a world with walls: per node its normal and the field's
    /// distance there (three `Fix128`). Version 2 held the normal only; its walls had no
    /// distances, so it is refused
    pub const SNAPSHOT_VERSION_WALLS: u16 = 5;
    /// The snapshot format version of a world with a yield ([`VonMises`]): version 1 or 2's
    /// layout with the yield stress (one `Fix128`) before the tail; 3 without walls, 4 with
    pub const SNAPSHOT_VERSION_PLASTIC: u16 = 3;
    /// The snapshot format version of a world with a yield and walls (version 4 held no node
    /// distances and is refused)
    pub const SNAPSHOT_VERSION_PLASTIC_WALLS: u16 = 6;

    /// The whole world as bytes: [`Self::restore`] makes a world that steps on bit for bit
    /// as this one.
    #[must_use]
    pub fn snapshot(&self) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(&Self::SNAPSHOT_MAGIC);
        let version = match (self.walls.is_some(), self.material.plastic.is_some()) {
            (false, false) => Self::SNAPSHOT_VERSION,
            (true, false) => Self::SNAPSHOT_VERSION_WALLS,
            (false, true) => Self::SNAPSHOT_VERSION_PLASTIC,
            (true, true) => Self::SNAPSHOT_VERSION_PLASTIC_WALLS,
        };
        out.extend_from_slice(&version.to_le_bytes());
        let mut put = |x: Fix128| {
            out.extend_from_slice(&x.hi.to_le_bytes());
            out.extend_from_slice(&x.lo.to_le_bytes());
        };
        let c = &self.config;
        put(c.origin[0]);
        put(c.origin[1]);
        put(c.cell);
        put(c.gravity[0]);
        put(c.gravity[1]);
        put(c.dt);
        put(c.ground.unwrap_or(Fix128::ZERO));
        put(self.material.youngs);
        put(self.material.poisson);
        put(self.material.density);
        let mx = self.material.maxwell;
        put(mx.map_or(Fix128::ZERO, |m| m.fraction));
        put(mx.map_or(Fix128::ZERO, |m| m.relaxation_time));
        for p in &self.particles {
            for x in [p.x[0], p.x[1], p.v[0], p.v[1], p.mass, p.area0] {
                put(x);
            }
            for m in [p.c, p.f, p.branch, p.branch_ref] {
                for row in m {
                    for x in row {
                        put(x);
                    }
                }
            }
        }
        if let Some(walls) = &self.walls {
            put(walls.friction);
            for (n, d) in walls.normals.iter().zip(&walls.distances) {
                put(n[0]);
                put(n[1]);
                put(*d);
            }
        }
        if let Some(vm) = self.material.plastic {
            put(vm.yield_stress);
        }
        // the fixed-size tail holds the integers and the count that sizes the particle block
        let mut tail = Vec::new();
        tail.extend_from_slice(&(c.nodes[0] as u64).to_le_bytes());
        tail.extend_from_slice(&(c.nodes[1] as u64).to_le_bytes());
        tail.push(u8::from(c.ground.is_some()));
        tail.push(match self.material.model {
            Mpm2dModel::FixedCorotated => 0,
            Mpm2dModel::NeoHookean => 1,
            Mpm2dModel::Fluid => 2,
        });
        tail.push(u8::from(mx.is_some()));
        tail.extend_from_slice(&(self.particles.len() as u64).to_le_bytes());
        out.extend_from_slice(&tail);
        out
    }

    /// The format versions [`Self::restore`] reads
    pub const SNAPSHOT_READABLE: [u16; 4] = [
        Self::SNAPSHOT_VERSION,
        Self::SNAPSHOT_VERSION_PLASTIC,
        Self::SNAPSHOT_VERSION_WALLS,
        Self::SNAPSHOT_VERSION_PLASTIC_WALLS,
    ];

    /// The world [`Self::snapshot`] wrote.
    ///
    /// # Errors
    ///
    /// [`Mpm2dError::SnapshotVersion`] for a version this build does not read (the walls of
    /// versions 2 and 4 hold no node distances); [`Mpm2dError::Invalid`] (`"snapshot"`) for a
    /// wrong magic, a length that does not match the particle count, a ground flag or model tag
    /// out of range, or a configuration or material [`Self::new`] refuses.
    pub fn restore(data: &[u8]) -> Result<Self, Mpm2dError> {
        if data.len() >= 6 && data[0..4] == Self::SNAPSHOT_MAGIC {
            let found = u16::from_le_bytes([data[4], data[5]]);
            if !Self::SNAPSHOT_READABLE.contains(&found) {
                return Err(Mpm2dError::SnapshotVersion {
                    found,
                    readable: &Self::SNAPSHOT_READABLE,
                });
            }
        }
        let world = Self::restore_body(data).ok_or(Mpm2dError::Invalid("snapshot"))?;
        // every path that sets F keeps det F > 0 (add_particle sets I, a step refuses an inverted
        // F), and the step's refusal of an inverting increment rests on it: a snapshot holding
        // det F <= 0 is refused here
        if let Some(k) = world
            .particles
            .iter()
            .position(|p| det(p.f) <= Fix128::ZERO)
        {
            return Err(Mpm2dError::Inverted { particle: k });
        }
        Ok(world)
    }

    fn restore_body(data: &[u8]) -> Option<Self> {
        const HEAD: usize = 6;
        const NUMS: usize = 12;
        const PER: usize = 22;
        const TAIL: usize = 8 + 8 + 1 + 1 + 1 + 8;
        if data.len() < HEAD + NUMS * 16 + TAIL || data[0..4] != Self::SNAPSHOT_MAGIC {
            return None;
        }
        let (has_walls, has_plastic) = match u16::from_le_bytes([data[4], data[5]]) {
            Self::SNAPSHOT_VERSION => (false, false),
            Self::SNAPSHOT_VERSION_WALLS => (true, false),
            Self::SNAPSHOT_VERSION_PLASTIC => (false, true),
            Self::SNAPSHOT_VERSION_PLASTIC_WALLS => (true, true),
            _ => return None,
        };
        let tail = &data[data.len() - TAIL..];
        // a slice of the wrong length (it cannot be one after the length checks above) is a
        // refused blob, not a panic
        let u = |b: &[u8]| <[u8; 8]>::try_from(b).ok().map(u64::from_le_bytes);
        let nodes = [
            usize::try_from(u(&tail[0..8])?).ok()?,
            usize::try_from(u(&tail[8..16])?).ok()?,
        ];
        let has_ground = match tail[16] {
            0 => false,
            1 => true,
            _ => return None,
        };
        let model = match tail[17] {
            0 => Mpm2dModel::FixedCorotated,
            1 => Mpm2dModel::NeoHookean,
            2 => Mpm2dModel::Fluid,
            _ => return None,
        };
        let has_maxwell = match tail[18] {
            0 => false,
            1 => true,
            _ => return None,
        };
        let count = usize::try_from(u(&tail[19..27])?).ok()?;
        // with walls: the friction and three numbers a node
        let wall_numbers = if has_walls {
            nodes[0]
                .checked_mul(nodes[1])?
                .checked_mul(3)?
                .checked_add(1)?
        } else {
            0
        };
        let want = count
            .checked_mul(PER * 16)?
            .checked_add(wall_numbers.checked_mul(16)?)?
            .checked_add(usize::from(has_plastic) * 16)?
            .checked_add(HEAD + NUMS * 16 + TAIL)?;
        if data.len() != want {
            return None;
        }
        let body = &data[HEAD..data.len() - TAIL];
        // every number of the body, read once: `body` is a whole count of 16-byte numbers (the
        // length check above), so a chunk of another length is a refused blob, not a panic
        let numbers = body
            .chunks_exact(16)
            .map(|b| {
                Some(Fix128 {
                    hi: i64::from_le_bytes(<[u8; 8]>::try_from(&b[0..8]).ok()?),
                    lo: u64::from_le_bytes(<[u8; 8]>::try_from(&b[8..16]).ok()?),
                })
            })
            .collect::<Option<Vec<Fix128>>>()?;
        let fix = |k: usize| numbers[k];
        let ground = fix(6);
        if !has_ground && ground != Fix128::ZERO {
            return None;
        }
        let config = Mpm2dConfig {
            origin: [fix(0), fix(1)],
            cell: fix(2),
            nodes,
            gravity: [fix(3), fix(4)],
            dt: fix(5),
            ground: has_ground.then_some(ground),
        };
        let maxwell = if has_maxwell {
            Some(Maxwell {
                fraction: fix(10),
                relaxation_time: fix(11),
            })
        } else {
            if fix(10) != Fix128::ZERO || fix(11) != Fix128::ZERO {
                return None;
            }
            None
        };
        let plastic = has_plastic.then(|| VonMises::new(numbers[numbers.len() - 1]));
        let material = Mpm2dMaterial::new(fix(7), fix(8), fix(9), model)
            .with_maxwell(maxwell)
            .with_plastic(plastic);
        let mut world = Self::new(config, material).ok()?;
        for i in 0..count {
            let k = NUMS + PER * i;
            world.particles.push(MpmParticle2 {
                x: [fix(k), fix(k + 1)],
                v: [fix(k + 2), fix(k + 3)],
                mass: fix(k + 4),
                area0: fix(k + 5),
                c: [[fix(k + 6), fix(k + 7)], [fix(k + 8), fix(k + 9)]],
                f: [[fix(k + 10), fix(k + 11)], [fix(k + 12), fix(k + 13)]],
                branch: [[fix(k + 14), fix(k + 15)], [fix(k + 16), fix(k + 17)]],
                branch_ref: [[fix(k + 18), fix(k + 19)], [fix(k + 20), fix(k + 21)]],
            });
        }
        if has_walls {
            let k = NUMS + PER * count;
            let friction = fix(k);
            if friction < Fix128::ZERO {
                return None;
            }
            let per_node = &numbers[k + 1..numbers.len() - usize::from(has_plastic)];
            world.walls = Some(Walls {
                friction,
                normals: per_node.chunks_exact(3).map(|n| [n[0], n[1]]).collect(),
                distances: per_node.chunks_exact(3).map(|n| n[2]).collect(),
            });
        }
        Some(world)
    }

    /// SHA-256 of [`Self::snapshot`]: equal for two worlds exactly when their configuration,
    /// material and particles are bit for bit equal
    #[must_use]
    pub fn state_digest(&self) -> [u8; 32] {
        use sha2::{Digest, Sha256};
        Sha256::digest(self.snapshot()).into()
    }
}

// The closed-form oracles of the 2D material point method compile as lib tests too (with the
// `mpm2d` feature), so their paths count in the `--lib` coverage. The implicit-step oracles
// (`tests/analytic_mpm2d_implicit.rs`, about 37 s under the ci-test profile) stay integration
// tests only: lib tests run once per mutant.
#[cfg(test)]
mod reach_edge {
    use super::*;

    /// The CFL check is strict: a squared speed equal to the squared reach is allowed (the
    /// particle moves exactly the shell's width), the next representable value above it is
    /// refused, the one below it allowed
    #[test]
    fn a_speed_at_the_reach_is_allowed_and_one_step_above_is_refused() {
        let reach_sq = Fix128::from_ratio(529, 1);
        let ulp = Fix128::from_raw(0, 1);
        assert!(!exceeds_reach(reach_sq, reach_sq));
        assert!(exceeds_reach(reach_sq + ulp, reach_sq));
        assert!(!exceeds_reach(reach_sq - ulp, reach_sq));
    }
}

#[cfg(test)]
#[path = "../tests/analytic_mpm2d_mass.rs"]
mod analytic_mpm2d_mass_oracle;
#[cfg(test)]
#[path = "../tests/analytic_mpm2d.rs"]
mod analytic_mpm2d_oracle;

#[cfg(test)]
#[allow(
    clippy::disallowed_methods,
    reason = "analytic reference: the singular values are evaluated in f64, never by the code under test"
)]
mod yield_clamp_tests {
    //! The yield clamp ([`yield_clamp`]) against an independent f64 closed form of the 2×2
    //! singular values, `σ1,2 = (√((a+d)² + (c−b)²) ± √((a−d)² + (b+c)²)) / 2` for
    //! `[[a, b], [c, d]]`. The bound `2⁻³⁸` counts the rounding as the integration oracle
    //! does (`tests/analytic_mpm2d_plastic.rs`): `1/r` with `k ≥ 2⁻²⁴` lifts `2⁻⁶⁴` to at
    //! most `2⁻⁴⁰` per operation, four deep.
    use super::*;

    fn fx(v: f64) -> Fix128 {
        Fix128::from_f64(v)
    }

    fn m(a: f64, b: f64, c: f64, d: f64) -> M2 {
        [[fx(a), fx(b)], [fx(c), fx(d)]]
    }

    fn sv(f: M2) -> (f64, f64) {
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

    fn bounds(k: f64) -> (Fix128, Fix128, Fix128) {
        let k = fx(k);
        let h = k / Fix128::from_int(2);
        (k.exp(), h.exp(), (-h).exp())
    }

    const TOL: f64 = 1.0 / (1u64 << 38) as f64;

    /// rotation by `t` radians times `x`
    fn rot(t: f64, x: M2) -> M2 {
        mul(m(t.cos(), -t.sin(), t.sin(), t.cos()), x)
    }

    #[test]
    fn a_yielding_stretch_is_pulled_to_the_yield_ratio_keeping_j_and_the_axes() {
        let k: f64 = 0.01;
        let cases = [
            ("uniaxial", m(1.2, 0.0, 0.0, 1.0)),
            ("shear", m(1.0, 0.3, 0.0, 1.0)),
            ("rotated shear", rot(0.7, m(1.0, 0.3, 0.0, 1.0))),
            ("a = d", m(1.0, 0.1, 0.1, 1.0)),
            ("b tiny", m(1.3, 1e-12, 1e-12, 0.9)),
            ("J to 0", m(2e-3, 1e-4, 0.0, 1e-3)),
        ];
        for (name, f) in cases {
            let (s1, s2) = sv(f);
            assert!(s1 / s2 > k.exp(), "{name}: the case must yield");
            let g = yield_clamp(f, bounds(k)).expect("a positive det S");
            let (t1, t2) = sv(g);
            assert!(
                ((t1 / t2) / k.exp() - 1.0).abs() <= TOL,
                "{name}: ratio {} vs e^k {}",
                t1 / t2,
                k.exp()
            );
            assert!(
                ((t1 * t2) / (s1 * s2) - 1.0).abs() <= TOL,
                "{name}: J {} vs {}",
                t1 * t2,
                s1 * s2
            );
            // the same rotation and axes: Rᵀ G is symmetric and commutes with Rᵀ F
            let r = rotation(f);
            let rt = [[r[0][0], r[1][0]], [r[0][1], r[1][1]]];
            let (s, sp) = (mul(rt, f), mul(rt, g));
            let to = |x: M2| {
                [
                    [x[0][0].to_f64(), x[0][1].to_f64()],
                    [x[1][0].to_f64(), x[1][1].to_f64()],
                ]
            };
            let (s, sp) = (to(s), to(sp));
            let scale = s1 * s1;
            let comm = (0..2)
                .flat_map(|i| (0..2).map(move |j| (i, j)))
                .map(|(i, j)| {
                    let a: f64 = (0..2)
                        .map(|q| s[i][q] * sp[q][j] - sp[i][q] * s[q][j])
                        .sum();
                    a.abs()
                })
                .fold(0.0, f64::max);
            assert!(comm <= TOL * scale, "{name}: the axes turned ({comm:.3e})");
            assert!(
                (sp[0][1] - sp[1][0]).abs() <= TOL * s1,
                "{name}: Rᵀ G is not symmetric"
            );
        }
    }

    #[test]
    fn a_non_yielding_or_isotropic_f_is_returned_untouched() {
        let k = 0.05;
        for (name, f) in [
            ("small stretch", m(1.01, 0.0, 0.0, 1.0)),
            ("rotated small shear", rot(1.1, m(1.0, 0.01, 0.0, 1.0))),
            ("r = 0", m(1.3, 0.0, 0.0, 1.3)),
            ("r = 0 rotated", rot(0.4, m(0.8, 0.0, 0.0, 0.8))),
            ("identity", m(1.0, 0.0, 0.0, 1.0)),
        ] {
            assert_eq!(yield_clamp(f, bounds(k)), Some(f), "{name}");
        }
    }

    #[test]
    fn the_uniaxial_yield_falls_at_the_cap() {
        // Hencky principal stress difference 2μ (ln σ1 − ln σ2): below the yield it is the
        // elastic one, past it the cap 2 τ_Y = 2 μ k; the yield point is σ1/σ2 = e^k
        let (mu, tau_y) = (3.0e4, 300.0);
        let k = tau_y / mu;
        let mut capped = 0;
        for n in 0..400 {
            let e = n as f64 * 0.0001;
            let f = m(1.0 + e, 0.0, 0.0, 1.0);
            let g = yield_clamp(f, bounds(k)).expect("a positive det S");
            let (t1, t2) = sv(g);
            let diff = 2.0 * mu * (t1 / t2).ln();
            if (1.0 + e).ln() <= k * (1.0 - 1e-9) {
                assert_eq!(g, f, "ε {e}: below the yield the stretch is untouched");
                assert!((diff - 2.0 * mu * (1.0 + e).ln()).abs() <= 2.0 * mu * TOL);
            } else if (1.0 + e).ln() > k * (1.0 + 1e-9) {
                assert!(
                    (diff - 2.0 * tau_y).abs() <= 2.0 * mu * TOL,
                    "ε {e}: stress difference {diff} vs the cap {}",
                    2.0 * tau_y
                );
                capped += 1;
            }
        }
        assert!(
            capped > 100,
            "the sweep must cross the yield ({capped} capped)"
        );
    }

    /// The fluid's Kirchhoff stress is `K (J − 1) J I`, `K = λ + μ`, at large area changes
    /// (oracle: the closed form; the co-rotated stress of `√J I`,
    /// `2μ (√J − 1) √J + λ (J − 1) J`, differs from it at second order in `J − 1`).
    #[test]
    fn the_fluid_stress_is_the_bulk_pressure_at_large_area_changes() {
        let (mu, lambda) = (fx(7.0e3), fx(2.0e4));
        for j in [0.5f64, 1.5] {
            let s = j.sqrt();
            let f = [[fx(s), Fix128::ZERO], [Fix128::ZERO, fx(s)]];
            let jf = det(f).to_f64();
            let want = (7.0e3 + 2.0e4) * (jf - 1.0) * jf;
            let tau = kirchhoff(Mpm2dModel::Fluid, f, mu, lambda);
            for (i, row) in tau.iter().enumerate() {
                for (k, v) in row.iter().enumerate() {
                    let w = if i == k { want } else { 0.0 };
                    assert!(
                        (v.to_f64() - w).abs() <= 1e-9 * want.abs(),
                        "J {j}: τ[{i}][{k}] {} vs {w}",
                        v.to_f64()
                    );
                }
            }
            let corot = kirchhoff(Mpm2dModel::FixedCorotated, f, mu, lambda)[0][0].to_f64();
            assert!(
                (corot - want).abs() > 1e2,
                "J {j}: the co-rotated stress {corot} is not told from {want}"
            );
        }
    }

    /// A yielding `S` whose `a d − b²` is not positive (`J → 0` rounded through) is refused,
    /// not pulled to a zero `F` (the step reports the particle inverted).
    #[test]
    fn a_yielding_s_without_a_positive_determinant_is_refused() {
        let k = 0.1;
        let one = Fix128::ONE;
        let tiny = Fix128::from_raw(0, 1);
        // a d − b² = 1 − (1 + 2⁻⁶⁴)² < 0 and 0 (exactly), both yielding (σ2 ≤ 0)
        for b in [one + tiny, one] {
            assert_eq!(clamp_symmetric(one, b, one, bounds(k)), None);
        }
        // a positive determinant just above: pulled, not refused
        let b = fx(0.999);
        assert!(matches!(
            clamp_symmetric(one, b, one, bounds(k)),
            Some(Some(_))
        ));
    }
}

fn particle_wall(st: &Stencil, walls: &Walls, ny: usize) -> (Fix128, V2) {
    let mut d = Fix128::ZERO;
    let mut n = [Fix128::ZERO; 2];
    for a in 0..3 { for c in 0..3 {
        let w = st.w[0][a] * st.w[1][c];
        let k = (st.base[0] + a) * ny + st.base[1] + c;
        d = d + w * walls.distances[k];
        n = [n[0] + w * walls.normals[k][0], n[1] + w * walls.normals[k][1]];
    } }
    let len = (n[0] * n[0] + n[1] * n[1]).sqrt();
    if len == Fix128::ZERO { (d, n) } else { (d, [n[0] / len, n[1] / len]) }
}
/// prototype: particle non-penetration with Coulomb friction, impulses on the grid
fn solve_contacts(stencils: &[Stencil], walls: &Walls, gm: &[Fix128], gv: &mut [V2], ny: usize, dt: Fix128, cell: Fix128, before: &[V2]) -> Vec<V2> {
    struct C { k: [(usize, Fix128, Fix128); 9], n: V2, b: Fix128, kinv: Fix128, ln: Fix128, lt: Fix128, who: u64 }
    let give = if probe::give() > 0.0 { Fix128::from_f64(1.0 / (probe::give() * 1000.0 * (1.0e5f64 * 0.7 / (1.3 * 0.4) / 1000.0).sqrt() * cell.to_f64() / 2.0 * dt.to_f64())) } else { Fix128::ZERO };
    let shell = cell * Fix128::from_ratio(3, 2);
    let mut cs: Vec<C> = Vec::new();
    for (who, st) in stencils.iter().enumerate() {
        let (d, n) = particle_wall(st, walls, ny);
        if d >= shell || n == [Fix128::ZERO; 2] { continue; }
        let mut k = [(0usize, Fix128::ZERO, Fix128::ZERO); 9];
        let mut kk = Fix128::ZERO;
        for a in 0..3 { for c in 0..3 {
            let w = st.w[0][a] * st.w[1][c];
            let idx = (st.base[0] + a) * ny + st.base[1] + c;
            let wm = if gm[idx] == Fix128::ZERO { Fix128::ZERO } else { w / gm[idx] };
            k[a * 3 + c] = (idx, w, wm);
            kk = kk + w * wm;
        } }
        let b = if d > Fix128::ZERO || probe::push() { -(d / dt) } else { Fix128::ZERO };
        // where the last step left this particle's impulses; the tangent is the one turned left of n
        let [ln, lt] = if probe::warm() { before.get(who).copied().unwrap_or([Fix128::ZERO; 2]) } else { [Fix128::ZERO; 2] };
        let lt = lt.max(-(walls.friction * ln)).min(walls.friction * ln);
        cs.push(C { k, n, b, kinv: Fix128::ONE / kk, ln, lt, who: who as u64 });
    }
    let vel = |c: &C, gv: &[V2]| { let mut v = [Fix128::ZERO; 2]; for &(i, w, _) in &c.k { v = [v[0] + w * gv[i][0], v[1] + w * gv[i][1]]; } v };
    let ke = |gv: &[V2]| gm.iter().zip(gv).map(|(m, v)| 0.5 * m.to_f64() * (v[0].to_f64().powi(2) + v[1].to_f64().powi(2))).sum::<f64>();
    let e0 = ke(gv);
    let p0 = (0..2).map(|r| gm.iter().zip(&*gv).map(|(m, v)| m.to_f64() * v[r].to_f64()).sum::<f64>()).collect::<Vec<_>>();
    for c in &cs { if c.ln != Fix128::ZERO || c.lt != Fix128::ZERO { for &(i, _, wm) in &c.k { gv[i] = [gv[i][0] + wm * (c.ln * c.n[0] - c.lt * c.n[1]), gv[i][1] + wm * (c.ln * c.n[1] + c.lt * c.n[0])]; } } }
    let count = cs.len();
    let total = probe::iters();
    for it in 0..total + 5 {
        let frozen = it >= total;
        for q in 0..count {
            let back = match probe::order() { 0 => false, 1 => it % 2 == 1, _ => true };
            let c = &mut cs[if back { count - 1 - q } else { q }];
            let v = vel(c, gv);
            let vn = v[0] * c.n[0] + v[1] * c.n[1];
            let ln = if give == Fix128::ZERO { (c.ln + (c.b - vn) * c.kinv).max(Fix128::ZERO) } else { (c.ln + (c.b - vn - give * c.ln) / (Fix128::ONE / c.kinv + give)).max(Fix128::ZERO) };
            let dn = ln - c.ln; c.ln = ln;
            if dn != Fix128::ZERO { for &(i, _, wm) in &c.k { gv[i] = [gv[i][0] + wm * dn * c.n[0], gv[i][1] + wm * dn * c.n[1]]; } }
            if frozen { continue; }
            let t = [-c.n[1], c.n[0]];
            let v = vel(c, gv);
            let vt = v[0] * t[0] + v[1] * t[1];
            let cap = walls.friction * c.ln;
            let lt = (c.lt - vt * c.kinv).max(-cap).min(cap);
            let d = lt - c.lt; c.lt = lt;
            if d != Fix128::ZERO { for &(i, _, wm) in &c.k { gv[i] = [gv[i][0] + wm * d * t[0], gv[i][1] + wm * d * t[1]]; } }
        }
    }
    if probe::extra() > 0.0 {
        let e = Fix128::from_f64(probe::extra());
        for c in &cs { for &(i, _, wm) in &c.k { gv[i] = [gv[i][0] + wm * e * c.ln * c.n[0], gv[i][1] + wm * e * c.ln * c.n[1]]; } }
    }
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for c in &cs { if c.ln > Fix128::ZERO { h = (h ^ (c.who + 1)).wrapping_mul(0x100_0000_01b3); } }
    probe::touched(h);
    let (mut rn, mut rt, mut sl, mut slack) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
    let mut sum = [0.0f64; 2];
    for c in &cs {
        let v = vel(c, gv);
        let t = [-c.n[1], c.n[0]];
        let (vn, vt) = ((v[0] * c.n[0] + v[1] * c.n[1]).to_f64(), (v[0] * t[0] + v[1] * t[1]).to_f64());
        let (kp, ln, lt) = (1.0 / c.kinv.to_f64(), c.ln.to_f64(), c.lt.to_f64());
        let r = kp * (ln - (ln - (vn - c.b.to_f64()) / kp).max(0.0)).abs();
        let cap = walls.friction.to_f64() * ln;
        let q = kp * (lt - (lt - vt / kp).clamp(-cap, cap)).abs();
        rn = rn.max(r); rt = rt.max(q); sl += ln; slack += ln * r + lt.abs() * q;
        for a in 0..2 { sum[a] += ln * c.n[a].to_f64() + lt * t[a].to_f64(); }
    }
    let mut load = 0.0f64;
    for r in 0..2 { let p1 = gm.iter().zip(&*gv).map(|(m, v)| m.to_f64() * v[r].to_f64()).sum::<f64>(); load = load.max((p1 - p0[r] - sum[r]).abs()); }
    let gain = ke(gv) - e0;
    probe::step([rn, rt, sl, gain, gain - slack, load, count as f64]);
    let mut after = vec![[Fix128::ZERO; 2]; stencils.len()];
    for c in &cs { after[c.who as usize] = [c.ln, c.lt]; }
    after
}
/// prototype: the contact solver with walls of any shape. A particle is a disc of `radius` cells. The step is solved without walls;
/// where that takes a disc into the wall, the face at the place it reaches is added, and the step is solved again, until no disc
/// is deeper than 1e-3 cell (a disc that starts deeper has to come out by that much, not at once)
#[allow(clippy::too_many_arguments)]
fn solve_corners(particles: &[MpmParticle2], cfg: &Mpm2dConfig, stencils: &[Stencil], walls: &Walls, field: &WallField, gm: &[Fix128], gv: &mut [V2], ny: usize, dt: Fix128, cell: Fix128, before: &[V2]) -> Result<Vec<V2>, Mpm2dError> {
    struct C { who: usize, n: V2, b: Fix128, ln: Fix128, lt: Fix128 }
    struct P { who: usize, key: usize, x: V2, k: [(usize, Fix128, Fix128); 9], kinv: Fix128, goal: Fix128 }
    let z = Fix128::ZERO;
    let (radius, start, uncapped, most) = probe::corner();
    let (radius, tol) = (cell * Fix128::from_f64(radius), cell * Fix128::from_ratio(1, 1000));
    let reach = cell * Fix128::from_int(2);
    let mut ps: Vec<P> = Vec::new();
    let mut faces: Vec<(usize, C)> = Vec::new();
    // the contact on each particle's own piece of the body, x + F (+-h/2, +-h/2), instead of a disc (a scratch setting): its four corners, and
    // the point of a side that faces a sharp corner of the wall; each with the grid's speed there
    let side = probe::side();
    let points = stencils.len();
    let weigh = |at: V2| -> Option<([(usize, Fix128, Fix128); 9], Fix128)> {
        let st = Stencil::new(cfg, Fix128::ONE / cfg.cell, at)?;
        let (mut k, mut sum, mut kk) = ([(0usize, z, z); 9], z, z);
        for a in 0..3 { for c in 0..3 {
            let idx = (st.base[0] + a) * ny + st.base[1] + c;
            let w = if gm[idx] == z { z } else { st.w[0][a] * st.w[1][c] };
            k[a * 3 + c] = (idx, w, z);
            sum = sum + w;
        } }
        if sum <= z { return None; }
        // nodes that carry nothing are left out and the rest made to add up to 1
        for q in &mut k { q.1 = q.1 / sum; if q.1 != z { q.2 = q.1 / gm[q.0]; kk = kk + q.1 * q.2; } }
        Some((k, Fix128::ONE / kk))
    };
    if let Some((half, _)) = &side {
        for (who, p) in particles.iter().enumerate() {
            if (field.0)(p.x).0 >= reach { continue; }
            for (c, (a, b)) in [(-1i64, -1i64), (1, -1), (1, 1), (-1, 1)].into_iter().enumerate() {
                let o = [*half * Fix128::from_int(a), *half * Fix128::from_int(b)];
                let at = [p.x[0] + p.f[0][0] * o[0] + p.f[0][1] * o[1], p.x[1] + p.f[1][0] * o[0] + p.f[1][1] * o[1]];
                let d = (field.0)(at).0;
                let Some((k, kinv)) = weigh(at) else { continue };
                ps.push(P { who, key: points + who * 5 + c, x: at, k, kinv, goal: if d < -tol { d + tol } else { z } });
            }
        }
    }
    for (who, st) in stencils.iter().enumerate() {
        if side.is_some() { break; }
        if probe::born().is_none() && particle_wall(st, walls, ny).0 >= reach + radius { continue; }
        let (d, n) = (field.0)(particles[who].x);
        let d = d - radius;
        if d >= reach { continue; }
        let (mut k, mut kk) = ([(0usize, z, z); 9], z);
        for a in 0..3 { for c in 0..3 {
            let w = st.w[0][a] * st.w[1][c];
            let idx = (st.base[0] + a) * ny + st.base[1] + c;
            let wm = if gm[idx] == z { z } else { w / gm[idx] };
            k[a * 3 + c] = (idx, w, wm);
            kk = kk + w * wm;
        } }
        // without the push back (a mutant's setting) a disc inside is left where it is
        let goal = if !probe::push() { d.min(z) } else if d < -tol && !uncapped { d + tol } else { z };
        if start && d < cell { faces.push((ps.len(), C { who, n: unit(n), b: (goal - d) / dt, ln: z, lt: z })); }
        ps.push(P { who, key: who, x: particles[who].x, k, kinv: Fix128::ONE / kk, goal });
    }
    let speed = |p: &P, gv: &[V2]| { let mut v = [z; 2]; for &(i, w, _) in &p.k { v = [v[0] + w * gv[i][0], v[1] + w * gv[i][1]]; } v };
    let give = |p: &P, gv: &mut [V2], j: V2| for &(i, _, wm) in &p.k { gv[i] = [gv[i][0] + wm * j[0], gv[i][1] + wm * j[1]]; };
    let ke = |gv: &[V2]| gm.iter().zip(gv).map(|(m, v)| 0.5 * m.to_f64() * (v[0].to_f64().powi(2) + v[1].to_f64().powi(2))).sum::<f64>();
    // the grid's velocity before any force of this step (the measures below read it, the solve does not)
    let mut old = vec![[0.0f64; 2]; gv.len()];
    if !probe::quiet() { for (p, st) in particles.iter().zip(stencils) { for a in 0..3 { for b in 0..3 {
        let (w, d) = ((st.w[0][a] * st.w[1][b]).to_f64(), st.dpos(cfg, a, b));
        let i = (st.base[0] + a) * ny + st.base[1] + b;
        let c = if probe::plain() { [[z; 2]; 2] } else { p.c };
        for r in 0..2 { old[i][r] += w * p.mass.to_f64() * (p.v[r] + c[r][0] * d[0] + c[r][1] * d[1]).to_f64(); }
    } } }
    for (o, m) in old.iter_mut().zip(gm) { if *m > z { for r in 0..2 { o[r] /= m.to_f64(); } } } }
    let total = probe::iters();
    // the mutants of solve_contacts: a face that gives way like a damper, impulses a share too large
    let give_way = if probe::give() > 0.0 { Fix128::from_f64(1.0 / (probe::give() * 1000.0 * (1.0e5f64 * 0.7 / (1.3 * 0.4) / 1000.0).sqrt() * cell.to_f64() / 2.0 * dt.to_f64())) } else { z };
    let (mut rounds, mut deepest) = (0, z);
    probe::lap(2);
    loop {
        if !faces.is_empty() {
            probe::tally(1, (total + 5) as u64);
            probe::tally(2, ((total + 5) * faces.len()) as u64);
            for it in 0..total + 5 {
                for q in 0..faces.len() {
                    let at = if it % 2 == 1 { faces.len() - 1 - q } else { q };
                    let (i, c) = &mut faces[at];
                    let p = &ps[*i];
                    let v = speed(p, gv);
                    let miss = c.b - v[0] * c.n[0] - v[1] * c.n[1];
                    let ln = if give_way == z { (c.ln + miss * p.kinv).max(z) } else { (c.ln + (miss - give_way * c.ln) / (Fix128::ONE / p.kinv + give_way)).max(z) };
                    let d = ln - c.ln; c.ln = ln;
                    if d != z { give(p, gv, [d * c.n[0], d * c.n[1]]); }
                    if it >= total { continue; }
                    let t = [-c.n[1], c.n[0]];
                    let v = speed(p, gv);
                    let cap = walls.friction * c.ln;
                    let lt = (c.lt - (v[0] * t[0] + v[1] * t[1]) * p.kinv).max(-cap).min(cap);
                    let d = lt - c.lt; c.lt = lt;
                    if d != z { give(p, gv, [d * t[0], d * t[1]]); }
                }
                if probe::tracing() {
                    // after this sweep: the largest normal and tangential residual, whose, the faces that push, the sum of the normal impulses
                    let (mut rn, mut rt, mut who, mut on, mut sum) = (0.0f64, 0.0f64, 0usize, 0usize, 0.0f64);
                    for (i, c) in &faces {
                        let (v, t, kp) = (speed(&ps[*i], gv), [-c.n[1], c.n[0]], 1.0 / ps[*i].kinv.to_f64());
                        let (ln, lt, cap) = (c.ln.to_f64(), c.lt.to_f64(), (walls.friction * c.ln).to_f64());
                        let vn = (v[0] * c.n[0] + v[1] * c.n[1]).to_f64() - c.b.to_f64();
                        let q = kp * (ln - (ln - vn / kp).max(0.0)).abs();
                        if q > rn { rn = q; who = c.who; }
                        rt = rt.max(kp * (lt - (lt - (v[0] * t[0] + v[1] * t[1]).to_f64() / kp).clamp(-cap, cap)).abs());
                        on += usize::from(c.ln > z); sum += ln;
                    }
                    probe::traced([rounds as f64, it as f64, rn, rt, who as f64, on as f64, faces.len() as f64, sum]);
                }
            }
        }
        probe::lap(3);
        probe::tally(0, 1);
        probe::tally(3, ps.len() as u64);
        // where does each disc end, and is that inside?
        let had = faces.len();
        deepest = z;
        for (i, p) in ps.iter().enumerate() {
            let v = speed(p, gv);
            let (d, n) = (field.0)([p.x[0] + dt * v[0], p.x[1] + dt * v[1]]);
            let short = d - if side.is_some() { z } else { radius } - p.goal;
            if short >= z { continue; }
            let n = unit(n);
            // a face it already has is only short by what the sweeps left
            let known = faces[..had].iter().any(|(j, c)| *j == i && c.n[0] * n[0] + c.n[1] * n[1] > Fix128::from_ratio(999_999, 1_000_000));
            if short < deepest { deepest = short; }
            if known { continue; }
            let first = !faces[..had].iter().any(|(j, _)| *j == i);
            let [ln, lt] = if probe::warm() && first { before.get(p.key).copied().unwrap_or([z; 2]) } else { [z; 2] };
            let lt = lt.max(-(walls.friction * ln)).min(walls.friction * ln);
            faces.push((i, C { who: p.who, n, b: v[0] * n[0] + v[1] * n[1] - short / dt, ln, lt }));
        }
        // a sharp corner of the wall inside a particle's piece, between the piece's own corners: the side it came in by is pushed back
        if let Some((_, corners)) = &side {
            let mut extra: Vec<(P, V2, Fix128)> = Vec::new();
            let mut i = 0;
            while i + 3 < ps.len() {
                let who = ps[i].who;
                if ps[i + 3].who != who { i += 1; continue; }
                if ps[i].key < points || (ps[i].key - points) % 5 != 0 { i += 1; continue; }
                let q: [V2; 4] = std::array::from_fn(|c| { let v = speed(&ps[i + c], gv); [ps[i + c].x[0] + dt * v[0], ps[i + c].x[1] + dt * v[1]] });
                for corner in corners {
                    let mut best: Option<(Fix128, usize, Fix128, V2)> = None;
                    let mut inside = true;
                    for c in 0..4 {
                        let (a, b) = (q[c], q[(c + 1) % 4]);
                        let t = [b[0] - a[0], b[1] - a[1]];
                        let l = (t[0] * t[0] + t[1] * t[1]).sqrt();
                        // the way into the piece (its corners go round anticlockwise while det F > 0)
                        let n = [-(t[1] / l), t[0] / l];
                        let r = [corner[0] - a[0], corner[1] - a[1]];
                        let deep = r[0] * n[0] + r[1] * n[1];
                        if deep <= z { inside = false; break; }
                        let u = (r[0] * t[0] + r[1] * t[1]) / (l * l);
                        if best.as_ref().is_none_or(|w| deep < w.0) { best = Some((deep, c, u, n)); }
                    }
                    let Some((deep, c, u, n)) = best.filter(|_| inside) else { continue };
                    let u = u.max(z).min(Fix128::ONE);
                    let (a, b) = (ps[i + c].x, ps[i + (c + 1) % 4].x);
                    let at = [a[0] + u * (b[0] - a[0]), a[1] + u * (b[1] - a[1])];
                    let Some((k, kinv)) = weigh(at) else { continue };
                    if -deep < deepest { deepest = -deep; }
                    let key = points + who * 5 + 4;
                    let known = faces[..had].iter().any(|(j, f)| ps[*j].key == key && f.n[0] * n[0] + f.n[1] * n[1] > Fix128::from_ratio(999_999, 1_000_000));
                    if !known { extra.push((P { who, key, x: at, k, kinv, goal: z }, n, deep)); }
                }
                i += 4;
            }
            for (p, n, deep) in extra {
                let v = speed(&p, gv);
                let first = !faces[..had].iter().any(|(j, _)| ps[*j].key == p.key);
                let [ln, lt] = if probe::warm() && first { before.get(p.key).copied().unwrap_or([z; 2]) } else { [z; 2] };
                let lt = lt.max(-(walls.friction * ln)).min(walls.friction * ln);
                faces.push((ps.len(), C { who: p.who, n, b: v[0] * n[0] + v[1] * n[1] + deep / dt, ln, lt }));
                ps.push(p);
            }
        }
        probe::lap(4);
        rounds += 1;
        if faces.len() == had || rounds > most { break; }
        for (i, c) in &faces[had..] { if c.ln != z || c.lt != z { give(&ps[*i], gv, [c.ln * c.n[0] - c.lt * c.n[1], c.ln * c.n[1] + c.lt * c.n[0]]); } }
    }
    if probe::quiet() { probe::cornered([rounds as f64, (deepest / cell).to_f64(), faces.len() as f64, 0.0, 0.0, 0.0, 0.0, 0.0]); } else { probe::cornered([rounds as f64, (deepest / cell).to_f64(), faces.len() as f64, faces.iter().map(|(_, c)| c.ln.to_f64() * c.n[0].to_f64() - c.lt.to_f64() * c.n[1].to_f64()).sum(), faces.iter().map(|(_, c)| c.ln.to_f64() * c.n[1].to_f64() + c.lt.to_f64() * c.n[0].to_f64()).sum(),
        // the contact's work: each impulse on the mean of its particle's speed before this step's forces and after them all. A block at
        // rest reads 0. Then the grid's kinetic energy before the forces and after
        faces.iter().map(|(i, c)| {
            let (j, v) = ([c.ln * c.n[0] - c.lt * c.n[1], c.ln * c.n[1] + c.lt * c.n[0]], speed(&ps[*i], gv));
            (0..2).map(|r| j[r].to_f64() * 0.5 * (v[r].to_f64() + ps[*i].k.iter().map(|q| q.1.to_f64() * old[q.0][r]).sum::<f64>())).sum::<f64>()
        }).sum(),
        gm.iter().zip(&old).map(|(m, v)| 0.5 * m.to_f64() * (v[0] * v[0] + v[1] * v[1])).sum(), ke(gv)]); }
    if !probe::quiet() {
    // the part of that work which is friction: the tangential impulses alone
    probe::rubbed(faces.iter().map(|(i, c)| {
        let (j, v) = ([-c.lt * c.n[1], c.lt * c.n[0]], speed(&ps[*i], gv));
        (0..2).map(|r| j[r].to_f64() * 0.5 * (v[r].to_f64() + ps[*i].k.iter().map(|q| q.1.to_f64() * old[q.0][r]).sum::<f64>())).sum::<f64>()
    }).sum());
    // what each particle loses to the grid and back: the spread of the speeds it brings to its nodes about the nodes' own, then the
    // spread of the nodes' new speeds about the affine one it takes away. Both are >= 0 and add up to the whole transfer's loss
    probe::lost(particles.iter().zip(stencils).map(|(p, st)| {
        let (m, quarter) = (p.mass.to_f64(), 0.25 * cell.to_f64().powi(2));
        let (pv, pc) = (p.v.map(|q| q.to_f64()), p.c.map(|r| r.map(|q| q.to_f64())));
        let (mut give, mut v, mut b) = (0.0f64, [0.0f64; 2], [[0.0f64; 2]; 2]);
        let mut near = [(0.0f64, [0.0f64; 2], [0.0f64; 2]); 9];
        for a in 0..3 { for c in 0..3 {
            let (w, d) = ((st.w[0][a] * st.w[1][c]).to_f64(), st.dpos(cfg, a, c).map(|q| q.to_f64()));
            let i = (st.base[0] + a) * ny + st.base[1] + c;
            let g = gv[i].map(|q| q.to_f64());
            near[a * 3 + c] = (w, d, g);
            for r in 0..2 {
                give += 0.5 * m * w * (pv[r] + pc[r][0] * d[0] + pc[r][1] * d[1] - old[i][r]).powi(2);
                v[r] += w * g[r];
                for q in 0..2 { b[r][q] += w * g[r] * d[q] / quarter; }
            }
        } }
        let take: f64 = near.iter().map(|(w, d, g)| (0..2).map(|r| 0.5 * m * w * (g[r] - v[r] - b[r][0] * d[0] - b[r][1] * d[1]).powi(2)).sum::<f64>()).sum();
        [give, take]
    }).collect());
    }
    // what the sweeps left, read as solve_contacts reads it, and which discs push
    let (mut rn, mut rt, mut h) = (0.0f64, 0.0f64, 0xcbf2_9ce4_8422_2325u64);
    for (i, c) in &faces {
        let (p, v, t) = (&ps[*i], speed(&ps[*i], gv), [-c.n[1], c.n[0]]);
        let (vn, vt, kp) = ((v[0] * c.n[0] + v[1] * c.n[1]).to_f64(), (v[0] * t[0] + v[1] * t[1]).to_f64(), 1.0 / p.kinv.to_f64());
        let (ln, lt, cap) = (c.ln.to_f64(), c.lt.to_f64(), (walls.friction * c.ln).to_f64());
        rn = rn.max(kp * (ln - (ln - (vn - c.b.to_f64()) / kp).max(0.0)).abs());
        rt = rt.max(kp * (lt - (lt - vt / kp).clamp(-cap, cap)).abs());
        if c.ln > z { h = (h ^ (c.who as u64 + 1)).wrapping_mul(0x100_0000_01b3); }
    }
    probe::touched(h);
    probe::step([rn, rt, 0.0, 0.0, 0.0, 0.0, faces.len() as f64]);
    if give_way == z && deepest < -tol { return Err(Mpm2dError::NotConverged { newton: rounds as u32 }); }
    if probe::extra() > 0.0 { let e = Fix128::from_f64(probe::extra()); for (i, c) in &faces { give(&ps[*i], gv, [e * c.ln * c.n[0], e * c.ln * c.n[1]]); } }
    let mut after = vec![[z; 2]; if side.is_some() { points * 6 } else { points }];
    for (i, c) in faces.iter().rev() {
        after[ps[*i].key] = [c.ln, c.lt];
        // the particle's own entry: the sum over its points
        if side.is_some() { after[c.who] = [after[c.who][0] + c.ln, after[c.who][1] + c.lt]; }
    }
    Ok(after)
}
fn unit(n: V2) -> V2 { let l = (n[0] * n[0] + n[1] * n[1]).sqrt(); if l == Fix128::ZERO { n } else { [n[0] / l, n[1] / l] } }
#[doc(hidden)]
#[allow(missing_docs)]
pub mod probe {
    use std::cell::RefCell;
    thread_local! { static R: RefCell<[f64; 2]> = const { RefCell::new([0.0; 2]) }; }
    // 0 rule, 1 sweeps, 2 order, 3 push back, 4 viscosity (s), 5 contact that gives way (times rho c; 0 = rigid)
    thread_local! { static K: RefCell<[f64; 6]> = const { RefCell::new([0.0, 30.0, 1.0, 1.0, 0.0, 0.0]) }; }
    thread_local! { static S: RefCell<[f64; 7]> = const { RefCell::new([0.0; 7]) }; }
    thread_local! { static T: RefCell<u64> = const { RefCell::new(0) }; }
    thread_local! { static X: RefCell<f64> = const { RefCell::new(0.0) }; }
    pub fn set(k: [f64; 6]) { K.with(|c| *c.borrow_mut() = k); }
    thread_local! { static W: RefCell<bool> = const { RefCell::new(false) }; }
    thread_local! { static D: RefCell<(f64, bool, bool, usize)> = const { RefCell::new((0.25, false, false, 4)) }; }
    thread_local! { static O: RefCell<[f64; 8]> = const { RefCell::new([0.0; 8]) }; }
    /// the corner rule: the disc's radius in cells, and the mutants: the face at the start place, no limit on how fast a deep disc leaves; the rounds
    pub fn set_corner(radius: f64, start: bool, uncapped: bool, rounds: usize) { D.with(|c| *c.borrow_mut() = (radius, start, uncapped, rounds)); }
    pub fn corner() -> (f64, bool, bool, usize) { D.with(|c| *c.borrow()) }
    pub fn cornered(x: [f64; 8]) { O.with(|c| *c.borrow_mut() = x); }
    thread_local! { static Q: RefCell<Vec<[f64; 2]>> = const { RefCell::new(Vec::new()) }; }
    pub fn lost(x: Vec<[f64; 2]>) { Q.with(|c| *c.borrow_mut() = x); }
    /// what each particle lost to the grid, and from the grid back, in the last step (J/m)
    pub fn last_lost() -> Vec<[f64; 2]> { Q.with(|c| c.borrow().clone()) }
    /// rounds, deepest (cells), faces, the walls' impulse x and y, the contact's work, the grid's kinetic energy before the forces and after, of the last step
    pub fn last_corner() -> [f64; 8] { O.with(|c| *c.borrow()) }
    thread_local! { static N: RefCell<f64> = const { RefCell::new(0.0) }; }
    /// the share of its own speed a particle keeps: v = the grid's + share * (its own - the grid's before the forces); 0 = the grid's alone
    pub fn set_own(x: f64) { N.with(|c| *c.borrow_mut() = x); }
    pub fn own() -> f64 { N.with(|c| *c.borrow()) }
    thread_local! { static B: RefCell<Option<std::rc::Rc<Vec<super::V2>>>> = const { RefCell::new(None) }; }
    /// take the weights where the particles are now for every later step (None: where they are in each step)
    pub fn set_born(x: Option<Vec<super::V2>>) { B.with(|c| *c.borrow_mut() = x.map(std::rc::Rc::new)); }
    pub fn born() -> Option<std::rc::Rc<Vec<super::V2>>> { B.with(|c| c.borrow().clone()) }
    thread_local! { static H: RefCell<(bool, [f64; 12])> = const { RefCell::new((false, [0.0; 12])) }; }
    /// count what of the grid's change the particles do not get; the sums of the last step: near the wall contact, force, both, then what an
    /// affine part carries of each, then the same six away from it (J/m)
    pub fn count(x: bool) { H.with(|c| c.borrow_mut().0 = x); }
    pub fn counting() -> bool { H.with(|c| c.borrow().0) }
    pub fn counted(x: [f64; 12]) { H.with(|c| c.borrow_mut().1 = x); }
    pub fn last_count() -> [f64; 12] { H.with(|c| c.borrow().1) }
    thread_local! { static I: RefCell<([f64; 4], Vec<(bool, u32)>)> = const { RefCell::new(([0.0; 4], Vec::new())) }; }
    pub fn netted(x: [f64; 4]) { I.with(|c| c.borrow_mut().0 = x); }
    pub fn last_net() -> [f64; 4] { I.with(|c| c.borrow().0) }
    /// how many steps ago the particle's contact last began or ended (0: in this step)
    pub fn aged(k: usize, on: bool) -> u32 { I.with(|c| { let v = &mut c.borrow_mut().1; if v.len() <= k { v.resize(k + 1, (false, 1000)); } let q = &mut v[k]; if q.0 == on { q.1 = q.1.saturating_add(1); } else { if q.0 { LIVES.with(|l| l.borrow_mut().1.push(q.1 + 1)); } *q = (on, 0); if on { LIVES.with(|l| { let b = &mut l.borrow_mut().0; if b.len() <= k { b.resize(k + 1, 0); } b[k] += 1; }); } } q.1 }) }
    thread_local! { static LIVES: RefCell<(Vec<u32>, Vec<u32>)> = const { RefCell::new((Vec::new(), Vec::new())) }; }
    /// how often each particle's contact began, and how many steps every ended contact lasted, since the last call to forget
    pub fn lives() -> (Vec<u32>, Vec<u32>) { LIVES.with(|l| l.borrow().clone()) }
    pub fn begins(k: usize) -> u32 { LIVES.with(|l| l.borrow().0.get(k).copied().unwrap_or(0)) }
    pub fn forget() { LIVES.with(|l| *l.borrow_mut() = (Vec::new(), Vec::new())); }
    thread_local! { static J: RefCell<Vec<(bool, usize)>> = const { RefCell::new(Vec::new()) }; }
    pub fn sorted(x: Vec<(bool, usize)>) { J.with(|c| *c.borrow_mut() = x); }
    /// of each particle in the last step: near the wall, and its class by the contacts around it
    pub fn last_sorted() -> Vec<(bool, usize)> { J.with(|c| c.borrow().clone()) }
    thread_local! { static M: RefCell<[f64; 8]> = const { RefCell::new([0.0; 8]) }; }
    pub fn ledger(x: [f64; 8]) { M.with(|c| *c.borrow_mut() = x); }
    pub fn last_ledger() -> [f64; 8] { M.with(|c| *c.borrow()) }
    thread_local! { static SIDE: RefCell<Option<(super::Fix128, Vec<super::V2>)>> = const { RefCell::new(None) }; }
    /// contact on the particles' own pieces: half their side at rest (m), and the wall's sharp corners
    pub fn set_side(x: Option<(super::Fix128, Vec<super::V2>)>) { SIDE.with(|c| *c.borrow_mut() = x); }
    pub fn side() -> Option<(super::Fix128, Vec<super::V2>)> { SIDE.with(|c| c.borrow().clone()) }
    thread_local! { static CLOCK: RefCell<(Option<fn() -> f64>, f64, [f64; 10], [u64; 4])> = const { RefCell::new((None, 0.0, [0.0; 10], [0; 4])) }; }
    /// time the parts of a step with this clock (s). 0 particles to grid, 1 grid, 2 contact: its points and the wall there, 3 its sweeps, 4 where
    /// each point arrives, 6 the rest of the contact, 7 grid to particles, 9 outside
    pub fn set_clock(x: Option<fn() -> f64>) { CLOCK.with(|c| *c.borrow_mut() = (x, x.map_or(0.0, |f| f()), [0.0; 10], [0; 4])); }
    pub fn lap(i: usize) { CLOCK.with(|c| { let mut c = c.borrow_mut(); if let Some(f) = c.0 { let t = f(); let d = t - c.1; c.2[i] += d; c.1 = t; } }); }
    /// 0 rounds, 1 sweeps, 2 faces swept, 3 wall reads on arrival
    pub fn tally(i: usize, n: u64) { CLOCK.with(|c| c.borrow_mut().3[i] += n); }
    pub fn laps() -> ([f64; 10], [u64; 4]) { CLOCK.with(|c| { let c = c.borrow(); (c.2, c.3) }) }
    thread_local! { static G: RefCell<bool> = const { RefCell::new(false) }; }
    pub fn set_plain(x: bool) { G.with(|c| *c.borrow_mut() = x); }
    pub fn plain() -> bool { G.with(|c| *c.borrow()) }
    thread_local! { static U: RefCell<bool> = const { RefCell::new(false) }; }
    /// leave out the measures no rule needs, for timing
    pub fn set_quiet(x: bool) { U.with(|c| *c.borrow_mut() = x); }
    pub fn quiet() -> bool { U.with(|c| *c.borrow()) }
    thread_local! { static Z: RefCell<f64> = const { RefCell::new(0.0) }; }
    pub fn rubbed(x: f64) { Z.with(|c| *c.borrow_mut() = x); }
    /// the friction's part of the contact's work in the last step (J/m)
    pub fn last_rub() -> f64 { Z.with(|c| *c.borrow()) }
    thread_local! { static Y: RefCell<Option<Vec<[f64; 8]>>> = const { RefCell::new(None) }; }
    /// record every sweep of the corner solve; the take of it ends the recording
    pub fn trace() { Y.with(|c| *c.borrow_mut() = Some(Vec::new())); }
    pub fn tracing() -> bool { Y.with(|c| c.borrow().is_some()) }
    pub fn traced(x: [f64; 8]) { Y.with(|c| if let Some(v) = c.borrow_mut().as_mut() { v.push(x); }); }
    pub fn take_trace() -> Vec<[f64; 8]> { Y.with(|c| c.borrow_mut().take().unwrap_or_default()) }
    /// start each step's contact from the last step's impulses
    pub fn set_warm(x: bool) { W.with(|c| *c.borrow_mut() = x); }
    pub fn warm() -> bool { W.with(|c| *c.borrow()) }
    /// a share of every solved normal impulse, given once more after the solve (0 = none)
    pub fn set_extra(x: f64) { X.with(|c| *c.borrow_mut() = x); }
    pub fn extra() -> f64 { X.with(|c| *c.borrow()) }
    fn get(i: usize) -> f64 { K.with(|c| c.borrow()[i]) }
    pub fn mode() -> usize { get(0) as usize }
    pub fn iters() -> usize { get(1) as usize }
    pub fn order() -> usize { get(2) as usize }
    pub fn push() -> bool { get(3) != 0.0 }
    pub fn visc() -> f64 { get(4) }
    pub fn give() -> f64 { get(5) }
    pub fn touched(h: u64) { T.with(|c| *c.borrow_mut() = h); }
    /// which particles carried a contact impulse in the last step, as one number
    pub fn touching() -> u64 { T.with(|c| *c.borrow()) }
    pub fn step(x: [f64; 7]) { S.with(|c| *c.borrow_mut() = x); }
    pub fn last() -> [f64; 7] { S.with(|c| *c.borrow()) }
    pub fn mom(x: f64) { R.with(|c| { let mut c = c.borrow_mut(); c[1] = c[1].max(x); }); }
    pub fn take() -> [f64; 2] { R.with(|c| std::mem::replace(&mut *c.borrow_mut(), [0.0; 2])) }
}
