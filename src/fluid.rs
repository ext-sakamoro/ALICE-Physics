//! Position-Based Fluids (PBF)
//!
//! SPH-based fluid simulation: PBF density constraints with an epsilon-softened multiplier
//! `lambda` (Macklin and Muller 2013; there is no compliance term, so this is not XPBD).
//! Supports SDF boundary containment and surface tension.
//!
//! # Algorithm (Macklin & Muller 2013)
//!
//! 1. Predict particle positions
//! 2. Iterate: rebuild the neighbour grid on the current predicted positions, compute
//!    density, solve density constraints
//! 3. Update velocities
//! 4. Apply viscosity and vorticity confinement
//!
//! # MODEL
//!
//! **Equations.** Macklin & Muller 2013, with the changes listed under "approximations":
//!
//! - density `rho_i = sum_j m W(x_i - x_j)` over fluid neighbours and fixed boundary
//!   particles (Akinci et al. 2012), poly6 kernel normalised to `integral W dV = 1`
//! - constraint `C_i = rho_i / rho_0 - 1`, gradient `grad_k C_i = (m / rho_0) grad W_ik`
//! - multiplier `lambda_i = -C_i / (S_i + eps * S_ref)`, `S_i = sum_k |grad_k C_i|^2`,
//!   `S_ref` = the same sum on the rest lattice (`rest_spacing`), so `eps` is unit-free
//! - correction `dx_i = (m / rho_0) sum_j (lambda_i + lambda_j) grad W_ij` (boundary
//!   particles contribute `lambda_j = 0`), applied Jacobi-style after every particle's
//!   `lambda` is known
//! - XSPH viscosity `v_i += c sum_j (m / rho_0) W_ij (v_j - v_i)` over fluid neighbours,
//!   an added kinematic viscosity of order `nu = c h^2 / dt`
//! - vorticity confinement (paper section 5) `omega_i = sum_j (m / rho_0) (v_j - v_i) x
//!   grad W_ij`, `N = eta / |eta|` with `eta_i = sum_j (m / rho_0) |omega_j| grad W_ij`,
//!   `dv_i = eps_v dt (N x omega_i)`, default `eps_v = 0.001`
//! - cohesion `dv_i = kappa dt (m / rho_0) sum_j (x_j - x_i) / r W_ij` (poly6) over fluid
//!   neighbours, default `kappa = 0.01`
//!
//! **Units.** SI (m, s, kg); `eps` and the surface weights are unit-free.
//!
//! **Conservation.** Total fluid momentum is conserved by the pairwise corrections; boundary
//! particles and density-map solids are fixed and take momentum out, as a wall does (the
//! force they take is reported by [`Fluid::boundary_force`] and [`Fluid::body_forces`]).
//! Mass is conserved exactly (particles are neither made nor removed). Kinetic energy is not
//! conserved: XSPH dissipates it at the rate of the added viscosity below, and vorticity
//! confinement adds energy (its `N x omega` push is balanced by no potential).
//!
//! Angular momentum is not conserved by the pairs: a push is central at the predicted
//! positions, while the velocity counts from the start of the substep
//! ([`Fluid::pair_angular`] reports the change). A body held together by an outside pull
//! `a = -k r` towards an axis, applied once per step, therefore gains spin about that axis
//! at the rate `k dt / substeps` (1/s), and the viscosity takes `c L substeps / dt` of it,
//! `L = sum_pairs (m / rho_0) W_ij d_ij^2 / sum_i r_i^2` with `d_ij` the pair's and `r_i` the
//! particle's distance across the axis; `L` falls as `(h / radius)^2`. A turn that is there
//! grows while `k dt / substeps > c L substeps / dt`, and levels off only when it has taken
//! up much of the pull (1,078 particles, `c = 1`: 4.8 rad/s after about 35 s). Measured with `k = 58`
//! 1/s^2, `dt = 1/60` s, `c = 0.3`, 1 substep, on a level frictionless floor, growth in 1/s
//! (computed / measured, one run each): 1,078 particles 0.74 / 0.76, 250 particles 0.44 /
//! 0.43-0.47; without viscosity 0.97 / 0.83-0.89. The `c` at which the computed growth is 0,
//! at 1 / 2 substeps: 1.27 / 0.32 for 1,078, 0.75 / 0.19 for 500, 0.55 / 0.14 for 250
//! particles, so more particles in a body of the same size need more substeps or viscosity.
//! Over 60 s, computed / measured: 1,078 particles with 2 substeps and `c = 0.3` 0.03 / 0.05,
//! with 1 substep and `c = 1` 0.21 / 0.24; 250 particles with 1 substep and `c = 1` do not
//! grow. So 2 substeps with `c = 0.3` are not enough for 1,078 particles: the turn grows
//! slowly, e-fold in about 20 s.
//!
//! **Approximations.** Departures from the paper, each measured on a 4x8x4 column at
//! `h = 2 s` with the default iteration and substep counts:
//!
//! - cohesion has no known range that holds a body together at rest: none of 19 settings with
//!   144 particles and 10 or 40 iterations (`kappa` 30 to 3300 m/s^2, `dt` 1/120 to 1/960 s,
//!   4 s each, so a slower settling is not excluded) came to rest in one piece. At `dt =
//!   1/120` s, 30 and 100 lie flat and slide, 300 stays in motion at 2-3 m/s and 1000 flies
//!   apart
//! - lattice-calibrated mass: the default `particle_mass` makes the rest lattice
//!   exactly `rho_0` (`m s^3 = rho_0 s^3` gives `1.010 rho_0` at `h = 2 s`, and that 1 %
//!   pushes a free block upward without bound); see [`FluidConfig::lattice_mass`]
//! - `C >= 0` clamped everywhere, as in the paper: a liquid carries no tension beyond its
//!   cohesion, so a stretched region is pulled together only by the cohesion term, never by
//!   a projection of `C < 0`. Measured 2026-11-18 with a weighted two-sided branch (since
//!   removed): projecting `C < 0` on a block laid out 15 % wide gave it a kinetic energy of
//!   239 J after one frame, 5e4 times the 0.0047 J the cohesion potential can release, and
//!   threw particles out at up to 4.5 m/s; with the clamp the kinetic energy stays below the
//!   cohesion energy released at every frame and the block contracts monotonically.
//! - XSPH strength `c = 0.3` (paper `0.01`): measured as the largest speed over the
//!   last 60 of 300 frames of a column under gravity, `c = 0.1` gives 0.03-0.13 m/s and
//!   bursts to 0.5 m/s over 900 frames, `c = 0.2` gives 0.04-0.13 m/s, `c = 0.3` gives
//!   0.024 m/s (`s = 0.05`). More iterations (20) or substeps (4, 8) did not remove the
//!   chatter at `c = 0.1`.
//! - settling time grows with the scale at `c = 0.3`, `h = 2 s`, 2 substeps: largest
//!   speed over the last 60 frames of the 4x8x4 column after 300 / 600 / 900 frames is
//!   0.003 / 0.0000 / 0.0000 m/s at `s = 0.05`, 0.22 / 0.026 / 0.036 at `s = 0.075`,
//!   0.16 / 0.13 / 0.025 at `s = 0.1` (the default). Density error (0.2-0.3 %) and the
//!   floor reaction (weight to 0.3 %) do not depend on it.
//! - artificial pressure off by default: `s_corr` pushes every pair apart and makes a
//!   free block expand (1.68x its height in 60 frames); kept as `artificial_pressure`
//!   (`k`, with `n = 4` and `dq = 0.2 h`, in `lambda` units).
//! - contact with solids: a particle centre inside a density-map solid
//!   ([`Fluid::with_sdf_body`]) is put back on the solid's surface along its SDF normal and
//!   loses its normal velocity (inelastic; a liquid at a wall does not bounce), and the
//!   momentum change is credited to that solid (each pass to its own solid). A centre inside
//!   two solids, or in a concave corner of one, is resolved one axis per pass: the passes
//!   repeat until no centre is inside, at most 4 per substep (2 resolve an orthogonal corner,
//!   one axis each; 4 cover a corner where two solids meet a wall), and
//!   [`Fluid::contact_left_inside`] counts what the cap leaves. Without it the map density alone left the
//!   layer next to a wall 0.013-0.015 m inside it at rest (measured 2026-11-18). Container
//!   colliders ([`Fluid::step_with_sdf`]) keep their restitution 0.5 for now. Measured: with
//!   restitution 0.5 on the solids too, the bounce during settling changes the packing and
//!   the cube two kernel radii above the floor reads `F_y / (rho_0 g V)` = 0.924; inelastic,
//!   0.995.
//! - friction at the solids ([`Fluid::set_body_friction`], off by default): after the contact,
//!   a particle that solid `k` pushed in this substep loses speed along the surface,
//!   `v_t' = v_t max(0, 1 - mu N / |v_t|)`. `v_t` is the velocity relative to the solid's
//!   point, less its part along the outward normal `n` of the solid's SDF. `N = max(0, w . n)`
//!   (m/s) with `w` the whole velocity change the solid gave the particle in the substep, by
//!   the density map and by the contact: under a layer of fluid the map carries a share of the
//!   load that depends on depth and spacing, and a bound from the contact alone would miss it.
//!   The position moves by `(v_t' - v_t) dt`, so a particle held on a slope does not creep. A
//!   point on level ground stops after `v^2 / (2 mu g)`, short of it by at most `v dt / 2`.
//!   One coefficient serves sticking and sliding. Two solids at one particle act in the order
//!   they were added, each with its own `N`, so the result can depend on that order where both
//!   slide. A solid refused during the step gives none for the rest of it. The tank, the fixed
//!   boundary particles and the containers of [`Fluid::step_with_sdf`] give none, and a fluid
//!   in a `PhysicsWorld` cannot be given any.
//! - ground resistance at the solids ([`Fluid::set_ground_resistance`], off by default): once a
//!   substep, after the viscosity, every connected piece of fluid is slowed as one body by each
//!   solid that carries it. `P` is the push of the solid on the piece in the substep (N, density
//!   map and contact, without friction, summed over the piece's particles), `p` its direction,
//!   `W = M |g|` the piece's weight, `U` its mean velocity less the solid's velocity at the
//!   piece's centre of mass, and `U_t = U - p (p . U)`. Every particle of the piece gets
//!   `dv = -s U_t`, `s = min(1, k dt load)`, `load = min(1, |P| / W)`, with `k` (1/s) the value
//!   of the solid. Places are not moved. Without a push, a weight or a `k` nothing happens.
//!   It reads the pushes and not the solid's field, so a solid refused during the step slows the
//!   fluid by every push it still gives: the contacts up to the refusal, and the density map to
//!   the end of the step. The friction reads the field and gives none from the refusal on.
//!   Under full load the way of a body thrown at `v` is `v dt (1 + (1 - s) + ...) = v / k` for
//!   every `dt` with `k dt <= 1`. Down a slope of angle `a` without friction it creeps at
//!   `g tan(a) / k`, less `g sin(a) dt`: the resistance holds nothing.
//!   The way `v / k`, and that a substep takes at most the share `k dt`, hold for each connected
//!   piece, not for the mean of parts that have come apart. A fluid without cohesion does come
//!   apart on a floor without friction: its pressure also pushes sideways.
//! - a piece is what pairs nearer than the kernel radius join, directly or through others; the
//!   viscosity's pass finds them. Solids and boundary particles join nothing. A drop is a piece
//!   of its own only from the kernel radius on: nearer than that it is slowed with the body it
//!   left, also in the air. Two bodies that touch are one piece.
//! - ground resistance is a reduced law: a drag along the ground proportional to the slip speed,
//!   as in a Navier slip condition, written for the mean motion of a piece. A film of viscosity
//!   `eta` and thickness `d` under a body of height `H` and density `rho` gives
//!   `k = eta / (rho H d)`. Chosen, not derived: the drag is spread over all particles of the
//!   piece, where a real one acts at the foot and shears the body; it grows with the load up to
//!   the weight and not beyond; `k` is one number. It is not friction: no threshold, no sticking,
//!   and a turning about the upright axis is not slowed. For a pool, a tank or a stream, one large
//!   piece each, it is the wrong model: a wave would be slowed as a whole.
//! - ground resistance and energy: seen from a solid with a given motion that does not turn, it
//!   changes the energy of a piece by `-M s (2 - s) |U_t|^2 / 2`, never upwards, also in the
//!   substep in which pieces part or meet. A solid of mass `S` that takes the reported impulse
//!   and moves freely gains none only while `s (1 + M / S) <= 2`; the caller keeps that bound.
//!   With several solids each takes its share after the one before, and the loads can add up to
//!   more than the weight. The solid gets the momentum the piece loses, applied at the piece's
//!   centre of mass. A piece across a periodic face has a centre between its two parts: the
//!   angular impulse, and the velocity of a turning solid read there, then say nothing. The
//!   tank, the fixed boundary particles and the containers of [`Fluid::step_with_sdf`] resist
//!   nothing, and a fluid in a `PhysicsWorld` cannot be given any.
//!   Cost, measured as time beside the same step without it, 4 iterations, one solid, 250, 1,000
//!   and 2,000 particles, on x86_64 and in WebAssembly: a body in one piece +0.2 to +2.0 %, a
//!   spray in which every particle is a piece of its own +4.8 to +6.3 %.
//! - friction holds only the layer a solid pushes on (within `h` of it). A liquid has no yield
//!   stress: what lies above flows over that layer, slowed by the viscosity term alone, so a
//!   heap on a slope still flows down whatever the coefficient.
//!   Measured (`examples/fluid_friction_slope.rs` with `all`: 0.4 x 0.2 x 0.4 m, 256 particles
//!   at `s` = 0.05 and 500 at 0.04, coefficient 0.5, `c = 0.3`, 2 substeps, 10 iterations,
//!   `dt` = 1/60 and 1/120, one run per row),
//!   mean downhill speed 2 to 3 s after the start, within one spacing of the floor / above
//!   it: 0.6 degrees at most 0.0006 / 0.0033 m/s, no steady direction; 3 degrees at most
//!   0.001 / 0.004 to 0.013 m/s; 10 degrees 0.001 to 0.014 / 0.08 to 0.12 m/s. So on 3 degrees
//!   and more a body keeps flowing.
//! - Newton 3 between the fluid and the solids holds to rounding: the neighbour grid is
//!   rebuilt on the predicted positions at the start of every constraint iteration, so every
//!   pair is found from both sides, and its two pushes are exact negatives (the `Fix128`
//!   products round to nearest and are sign-symmetric), so the pair terms cancel exactly.
//!   What separates the fluid-side total ([`Fluid::boundary_force`]) from the solids' forces
//!   ([`Fluid::body_forces`]) is then only rounding: each particle correction is rounded
//!   twice (by the particle volume and the relaxation), at most `2^-64` m in all, for `n`
//!   particles on each of the `iterations`, and the two sides are multiplied by `m / dt^2`
//!   separately (half an ulp of force each, `dt` the substep), so per component
//!   `|sum| <= (n iterations m / dt^2 + bodies + 1) 2^-64` N on every frame. Measured
//!   (2026-11-18): with the grid built once per substep, the corrections moved the particles
//!   off the cells the grid was built on, a pair near a cell edge was found from one side
//!   only, and the sum was 0 to 3.3e-9 of the fluid-side total depending on the initial
//!   placement (3.4e-5 N of 2.98e4 N, about 1e6 times this bound on the cube scene); rebuilt
//!   every iteration, the sum stays within the bound, at no measurable cost. The per-push
//!   check that sees a grid built once per substep is one frame from a stored state
//!   (`tests/analytic_fluid_newton_fixture.rs`: the cube two kernel radii above the floor,
//!   3008 particles, at frame 124 of its run, damped at `-60 ln 0.99` 1/s: the undamped run
//!   of that scene never moves a pair across a cell edge inside the iterations over frames 0
//!   to 899, measured 2026-12-16): with that grid the step gives 9.18e5 times the
//!   bound, with the grid of every iteration 2.7e-3 (measured 2026-11-19). The 900-frame cube
//!   run (the weekly runs of `tests/analytic_fluid_sdf_body.rs`, measured with the earlier
//!   damped water) saw it too (1.45e6 times the bound); the two
//!   small scenes of the unit tests do not move a particle across a cell inside the
//!   iterations and stay bit-identical either way.
//! - the stages after the constraint find every pair from both sides too: the viscosity, the
//!   cohesion and the vorticity read a grid built after the last thing that moves a particle
//!   (constraint, contact, friction, tank). The pair terms of the viscosity and the cohesion
//!   are exact negatives, so these two change the summed speed by one rounding a particle, at
//!   most `n 2^-64` m/s a component; the vorticity finds every pair but promises no balance.
//!   Checked against the sum over all pairs in `tests/analytic_fluid_pair_balance.rs`.
//! - periodic axes: until the end of a substep a particle may stand outside `[lo, hi)`. The
//!   density and the three stages above look for its neighbours from its place shifted into the
//!   range by whole periods, where a copy of every neighbour is in the grid, so there too every
//!   pair is found from both sides. The shift is exact and moves nothing.
//! - cost of the last build and of the shift, together, against a step without them, counted in
//!   instructions on scenes without a solid and without gravity, one substep a step, with none,
//!   one and three periodic axes. A body in one piece, viscosity alone, at 1 / 4 / 10 iterations:
//!   250 particles +0.55 to +1.77 / -0.46 to -0.27 / -0.91 to -0.75 %, 2,000 particles 1.39 to
//!   1.89 % less. The same bodies at 4 iterations with cohesion or vorticity beside it: 0.17 to
//!   1.66 % less. 250 particles spread out, 4 spacings apart, viscosity alone: +50.9 to +54.0 /
//!   +15.8 to +17.3 / +6.9 to +8.0 %, because a build costs the number of cells beside the
//!   number of particles and the rest of their step is small. Not counted: more than one
//!   substep, particles 10 spacings apart, and time.
//! - the side-wall load is not isotropic at the floor/wall junction and under the free
//!   surface (measured 2026-11-18 on the 4x8x4 column after 900 frames): the x+ wall load
//!   in 0.1 m bins, divided by the vertical load `rho_0 g (H - y)` on the same bin, is
//!   1.203 / 1.136 in the bottom two bins, 1.00-1.01 at 0.2-0.5 m and 0.899 / 0.804 / 0.488
//!   under the surface (with the weighted two-sided branch: 1.150 / 1.130, 0.99-1.01,
//!   0.876 / 0.766 / 0.480). 4x the iterations cut the bottom density residual 6x and 2x the
//!   substeps 4x while the ratios stay within 0.05 of these values, so it is a property of
//!   the converged projection (one-sided support under the surface, the junction at the
//!   floor), not of convergence. The total over the wall (1.054; 1.035 two-sided) is read
//!   as a sum of these and hides the profile; the per-bin oracle reads the bins. The boundary itself is complete: two
//!   layers fill the kernel support at walls, edges and corners
//!   (`tests/analytic_fluid_boundary_support.rs`).
//! - periodic axes ([`FluidConfig::periodic`]): a particle within `h` of a periodic face is
//!   repeated, shifted by the period, in the neighbour grid (fluid and boundary particles
//!   alike, corners and edges by every combination of shifts, as many periods as reach
//!   `h`), and positions wrap into `[lo, hi)` at the end of each substep; with a period
//!   shorter than `h` a particle also sees its own images, as in the periodic medium it
//!   stands for. Density-map solids and SDF colliders are not repeated.
//! - frame damping is an artificial drag and is off by default: `damping_rate` `k` (1/s)
//!   multiplies every velocity by `exp(-(k dt))` once per `step(dt)`, after the last substep
//!   (so after gravity, the density constraint, contacts, viscosity, cohesion and vorticity
//!   of every substep). A free velocity decays as `exp(-k t)` whatever `dt` and `substeps`
//!   are. Under a constant acceleration `a` the velocity tends to
//!   `a dt e / (1 - e)` with `e = exp(-(k dt))`, which is `a / k` only for `k dt << 1`.
//!   The chatter, settling, density and wall-load numbers above were measured with 0.99 of a
//!   velocity kept per 1/60 s (`k = 0.603`). Undamped, the default 4x8x4 column keeps moving for
//!   longer: its kinetic energy is 0.24 J at frame 390 and 0.003 J at frame 600, never above the
//!   potential energy it has released, and its wall-load ratios averaged over frames 601-900 are
//!   1.129 / 1.125 at the floor, 0.99-1.04 at 0.2-0.5 m and 0.879 / 0.739 / 0.438 under the
//!   surface (measured 2026-12-15).
//! - known gap, energy: the density constraint is not energy-monotone. In the default 4x8x4
//!   column (127 kg, 48.7 J released over 10 s) the total energy rises by up to 3.5 J in the
//!   frame of the first impact (frame 29; 3.5 J with damping too), by 6.1 J in all around it,
//!   and by 0.95 J between frames 120 and 180 (measured 2026-12-15).
//! - known gap, dissipation floor: the scheme's numerical dissipation has no derived lower
//!   bound. The settled column loses energy (largest gain after 5 s -0.0232 J), and a
//!   velocity 5 % too large after every substep still loses it (-0.0130 J, measured
//!   2026-12-16), so an energy budget of the form "gains no energy" cannot see that error.
//!   That budget, `M g H e_all / 2` = 3.80 J for the column, is derived from a premise: the
//!   mean `|rho / rho_0 - 1|` over all particles of the settled column is at most
//!   `e_all = 0.0075` (premise, measured 0.0071 on 2026-12-16, may only tighten), asserted in
//!   the same frames. 10 % instead of 5 % blows the column up within 8 s.
//! - known gap, floor/wall junction: the lowest 0.1 m of a side wall carries 1.129 times the
//!   hydrostatic load (undamped, frames 601-900), where a pressure read at most half a bin
//!   below the bin's centre allows 1.067.
//!
//! **Range.** Weakly compressible water-like fluids at `h ~ 2 s`, frame `dt` up to 1/60 s
//! with two substeps; density error of a resting column under gravity is ~0.3 %. Not
//! valid for free surfaces without boundary particles below them (particles near an
//! unsupported wall see too few neighbours and sink).
//!
//! **Validation.** `tests/analytic_fluid_pbf_density.rs::rest_block_without_gravity_stays_at_rest::column_under_gravity_settles_and_the_floor_carries_its_weight::floor_reaction_is_zero_without_boundary_particles::default_mass_makes_the_rest_lattice_exactly_rho0::box_boundary_counts_match_the_closed_form::stretched_block_contracts_under_cohesion_within_its_energy_budget::stretched_block_drift_without_xsph_follows_the_damped_closed_form::floor_reaction_scales_with_the_particle_mass::side_wall_load_per_height_bin_matches_the_hydrostatic_profile::settled_column_does_not_depend_on_the_substep_count`: hydrostatics two ways, the floor
//! reaction against the weight M g (1.00006 at 900 frames) and the force on a side
//! wall against the integral of the linear pressure, rho_0 g H^2 D / 2 with
//! H = M / (rho_0 W D) (1.035; the floor balance holds for any pressure profile, the
//! wall force only for a linear one); column density; a resting block staying at rest;
//! a block laid out 15 % wide contracting to rho_0; the same answer at 4 substeps and
//! at 2.5x the mass.
//! Periodic axes: `tests/analytic_fluid_periodic.rs::a_lattice_filling_a_fully_periodic_box_has_one_density::the_same_lattice_without_periodic_axes_has_thinner_faces::two_particles_across_the_seam_push_each_other_apart_equally::a_block_across_the_seam_ends_as_the_same_block_away_from_it::a_uniform_stream_through_the_seam_stays_uniform_and_inside_the_period::a_period_shorter_than_the_kernel_radius_gives_the_same_lattice_density::an_empty_or_reversed_range_is_not_a_period`:
//! a lattice filling a box periodic on every axis has one density, bit for bit, equal to
//! rho_0 (translation invariance; without the images a corner particle has under half);
//! mirrored particles across the seam move exactly oppositely; a block across the seam
//! ends bit-equal (modulo the period) to the same block away from it; a uniform stream
//! through the seam stays uniform and inside the period; periods of one spacing, `h` and
//! `1.5 h` give the density of the large box bit for bit (the same infinite lattice).
//!
//! Friction: `tests/analytic_fluid_friction.rs::a_point_on_level_ground_stops_after_the_coulomb_distance::a_point_on_a_slope_above_the_friction_angle_slides_at_the_closed_form::a_moving_floor_takes_a_point_along_and_not_faster::a_sliding_layer_is_slowed_by_mu_times_the_whole_normal_push::momentum_and_angular_momentum_close_with_the_solids`:
//! the stopping distance `v^2 / (2 mu g)`, the slide `g (sin t - mu cos t)`, a moving floor's
//! speed after `v / (mu g)`, `mu` times the weight on a sliding layer, and both ledgers.
//!
//! Ground resistance: `tests/analytic_fluid_ground_resistance.rs::a_point_loses_the_share_of_every_substep_and_goes_the_way_of_any_width::a_point_on_a_slope_comes_to_the_closed_speed::a_body_follows_its_pushes_and_never_goes_less_than_v_over_k::every_particle_of_a_body_gets_the_change_worked_out_from_its_push::every_piece_is_slowed_by_itself_and_what_flies_is_not::parting_and_meeting_adds_no_energy::the_ledgers_close_with_a_turning_ground`:
//! the way `v / k` at three substep widths, the speed on a slope, the share worked out again from
//! the pushes for one body and for several pieces, the energy around a parting and a meeting, and
//! both ledgers.
//!
//! **Tiers.** L0 only.
//!
//! **Known defects.** `tests/analytic_fluid_pbf_density.rs::submerged_cube_feels_the_archimedes_force`:
//! a cube of boundary particles in place of fluid is pushed up by 1.535 rho_0 g V.
//!
//! Author: Moroya Sakamoto

use crate::math::{Fix128, Vec3Fix};
#[cfg(feature = "std")]
use crate::sdf_collider::SdfCollider;
use crate::spatial::SpatialGrid;

#[cfg(not(feature = "std"))]
use alloc::vec;
#[cfg(not(feature = "std"))]
use alloc::vec::Vec;

// ============================================================================
// Fluid Configuration
// ============================================================================

/// A damping rate in 1/s, zero or above: a velocity keeps `exp(-(rate * dt))` of itself over
/// `dt`. A negative rate would feed energy into the fluid, so it cannot be built, and no
/// step has to check for one.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DampingRate(Fix128);

/// The negative rate [`DampingRate::new`] refused
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NegativeDampingRate(pub Fix128);

impl core::fmt::Display for NegativeDampingRate {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(
            f,
            "a damping rate of {} per second is negative",
            self.0.to_f64()
        )
    }
}

impl core::error::Error for NegativeDampingRate {}

impl DampingRate {
    /// No damping
    pub const NONE: Self = Self(Fix128::ZERO);

    /// The rate `per_second` (1/s)
    ///
    /// # Errors
    ///
    /// [`NegativeDampingRate`] below zero (a `Fix128` is always finite).
    pub fn new(per_second: Fix128) -> Result<Self, NegativeDampingRate> {
        if per_second < Fix128::ZERO {
            return Err(NegativeDampingRate(per_second));
        }
        Ok(Self(per_second))
    }

    /// The rate in 1/s
    #[must_use]
    pub const fn per_second(self) -> Fix128 {
        self.0
    }

    /// The share of a velocity kept over `dt` (s), `exp(-(rate * dt))`; exactly one at rate 0
    #[must_use]
    pub fn kept_over(self, dt: Fix128) -> Fix128 {
        if self.0.is_zero() {
            return Fix128::ONE;
        }
        (-(self.0 * dt)).exp()
    }
}

/// A Coulomb friction coefficient, zero or above (no unit). A negative one would push a
/// particle along its slip, so it cannot be built, and no step has to check for one.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FrictionCoefficient(Fix128);

/// The negative coefficient [`FrictionCoefficient::new`] refused
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NegativeFriction(pub Fix128);

impl core::fmt::Display for NegativeFriction {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(
            f,
            "a friction coefficient of {} is negative",
            self.0.to_f64()
        )
    }
}

impl core::error::Error for NegativeFriction {}

impl FrictionCoefficient {
    /// No friction
    pub const NONE: Self = Self(Fix128::ZERO);

    /// The coefficient `mu`
    ///
    /// # Errors
    ///
    /// [`NegativeFriction`] below zero (a `Fix128` is always finite).
    pub fn new(mu: Fix128) -> Result<Self, NegativeFriction> {
        if mu < Fix128::ZERO {
            return Err(NegativeFriction(mu));
        }
        Ok(Self(mu))
    }

    /// The coefficient
    #[must_use]
    pub const fn value(self) -> Fix128 {
        self.0
    }
}

/// What friction did at one solid over a step ([`Fluid::body_friction_impulses`])
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BodyFriction {
    /// The friction impulse on the solid (N s); the fluid got its negative
    pub impulse: Vec3Fix,
    /// The normal push the friction was bounded by, `sum m N` over the particles and
    /// substeps (N s): the length of `impulse` is at most the coefficient times this
    pub push: Fix128,
}

impl BodyFriction {
    /// No friction and no push
    pub const ZERO: Self = Self {
        impulse: Vec3Fix::ZERO,
        push: Fix128::ZERO,
    };
}

/// The resistance of a solid to a piece of fluid sliding on it as a whole, in 1/s, zero or
/// above: the share of the piece's mean speed along the solid that is lost per second while the
/// solid carries the piece's weight. A negative one would drive the piece, so it cannot be
/// built, and no step has to check for one.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GroundResistance(Fix128);

/// The negative rate [`GroundResistance::new`] refused
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NegativeGroundResistance(pub Fix128);

impl core::fmt::Display for NegativeGroundResistance {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(
            f,
            "a ground resistance of {} per second is negative",
            self.0.to_f64()
        )
    }
}

impl core::error::Error for NegativeGroundResistance {}

impl GroundResistance {
    /// No resistance
    pub const NONE: Self = Self(Fix128::ZERO);

    /// The rate `per_second` (1/s)
    ///
    /// # Errors
    ///
    /// [`NegativeGroundResistance`] below zero (a `Fix128` is always finite).
    pub fn new(per_second: Fix128) -> Result<Self, NegativeGroundResistance> {
        if per_second < Fix128::ZERO {
            return Err(NegativeGroundResistance(per_second));
        }
        Ok(Self(per_second))
    }

    /// The rate in 1/s
    #[must_use]
    pub const fn value(self) -> Fix128 {
        self.0
    }

    /// The share of the mean speed taken in a substep of `dt` under `load` (0 to 1):
    /// `min(1, rate * dt * load)`, also where `rate * dt` is beyond the number range
    #[cfg(feature = "std")]
    fn share(self, dt: Fix128, load: Fix128) -> Fix128 {
        match self.0.checked_mul(dt).and_then(|s| s.checked_mul(load)) {
            Some(share) if share < Fix128::ONE => share,
            _ => Fix128::ONE,
        }
    }
}

/// What the ground resistance did at one solid over a step
/// ([`Fluid::ground_resistance_impulses`])
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GroundDrag {
    /// Its impulse on the solid (N s); the fluid got the negative
    pub impulse: Vec3Fix,
    /// The time the solid carried the largest piece, each substep counted with the share of
    /// the piece's weight it carried, at most 1 (s). Between pieces of one size the one with
    /// the lowest particle number counts.
    pub loaded_time: Fix128,
}

impl GroundDrag {
    /// No impulse and no load
    pub const ZERO: Self = Self {
        impulse: Vec3Fix::ZERO,
        loaded_time: Fix128::ZERO,
    };
}

/// Connected pieces: every number points to a lower one of its piece, or to itself when it is
/// the lowest, so what a piece is called does not depend on the order of the joining
struct Pieces {
    lower: Vec<usize>,
}

impl Pieces {
    /// `n` particles, none joined
    fn apart(n: usize) -> Self {
        Self {
            lower: (0..n).collect(),
        }
    }

    /// The lowest number of the piece of `i`
    fn lowest(&mut self, mut i: usize) -> usize {
        while self.lower[i] != i {
            self.lower[i] = self.lower[self.lower[i]];
            i = self.lower[i];
        }
        i
    }

    /// `a` and `b` are in one piece
    fn join(&mut self, a: usize, b: usize) {
        let (a, b) = (self.lowest(a), self.lowest(b));
        self.lower[a.max(b)] = a.min(b);
    }

    fn count(&self) -> usize {
        self.lower
            .iter()
            .enumerate()
            .filter(|(i, l)| i == *l)
            .count()
    }

    /// For each particle the place of its piece among the pieces, ordered by their lowest
    /// particle, and the number of pieces
    #[cfg(feature = "std")]
    fn numbered(mut self) -> (Vec<usize>, usize) {
        let mut count = 0;
        let mut place = vec![0; self.lower.len()];
        for i in 0..place.len() {
            let lowest = self.lowest(i);
            if lowest == i {
                place[i] = count;
                count += 1;
            } else {
                place[i] = place[lowest];
            }
        }
        (place, count)
    }
}

/// Fluid simulation configuration
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FluidConfig {
    /// Rest density (kg/m^3)
    pub rest_density: Fix128,
    /// Smoothing kernel radius
    pub kernel_radius: Fix128,
    /// Number of solver iterations
    pub iterations: usize,
    /// Number of substeps
    pub substeps: usize,
    /// Gravity vector
    pub gravity: Vec3Fix,
    /// Damping rate in 1/s ([`DampingRate::NONE`] by default): every velocity is multiplied by
    /// `exp(-(damping_rate * dt))` once per `step(dt)` call, after the substeps, so the
    /// loss per second depends neither on `dt` nor on `substeps` (the convention of
    /// [`crate::solver::SolverConfig::damping_rate`])
    pub damping_rate: DampingRate,
    /// Viscosity coefficient (XSPH)
    pub viscosity: Fix128,
    /// Vorticity confinement strength ε (`Δv = ε · dt · N × ω`, PBF §5)
    pub vorticity_strength: Fix128,
    /// Surface tension / cohesion coefficient κ
    /// (`Δv_i = κ · dt · Σ_j (m_j/ρ₀) (x_j − x_i)/r · W_ij`)
    pub surface_tension: Fix128,
    /// Particle mass (default: [`FluidConfig::lattice_mass`] of the rest lattice)
    pub particle_mass: Fix128,
    /// Constraint relaxation parameter (scales the position correction)
    pub relaxation: Fix128,
    /// Rest particle spacing `s`: sets the reference `S_ref` that makes the constraint
    /// softening unit-free (default `h / 2`)
    pub rest_spacing: Fix128,
    /// Constraint softening for `C >= 0`, relative to `S_ref`
    pub epsilon: Fix128,
    /// Artificial pressure `k` of `s_corr = -k (W(r) / W(0.2 h))^4`, in units of the
    /// reference multiplier `1 / S_ref`; `0` (default) disables it
    pub artificial_pressure: Fix128,
    /// Periodic axes (x, y, z): `Some(axis)` makes the axis wrap with period
    /// `hi - lo` (see [`PeriodicAxis`]); `None` (default) leaves it open. A particle sees
    /// every periodic image of the particles and boundary particles within its kernel
    /// radius, and positions are wrapped into `[lo, hi)` at the end of every substep.
    /// Density-map solids and SDF colliders are not repeated.
    pub periodic: [Option<PeriodicAxis>; 3],
}

/// One periodic axis `[lo, hi)` of a fluid ([`FluidConfig::periodic`]): only a non-empty
/// range can be made, so every value of this type is a valid period.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PeriodicAxis {
    lo: Fix128,
    hi: Fix128,
}

impl PeriodicAxis {
    /// The axis `[lo, hi)`; `None` when `hi <= lo` (no period).
    #[must_use]
    pub fn new(lo: Fix128, hi: Fix128) -> Option<Self> {
        if hi > lo {
            Some(Self { lo, hi })
        } else {
            None
        }
    }

    /// Lower end (included)
    #[must_use]
    pub fn lo(&self) -> Fix128 {
        self.lo
    }

    /// Upper end (excluded)
    #[must_use]
    pub fn hi(&self) -> Fix128 {
        self.hi
    }

    /// The shifts `k (hi - lo)` (k = 0 included) that bring `c` within `reach` of the
    /// range: `lo - reach <= c + shift < hi + reach`, in increasing order
    fn shifts_within(&self, c: Fix128, reach: Fix128, out: &mut Vec<Fix128>) {
        out.clear();
        let l = self.hi - self.lo;
        // start from the shift that puts c at or above lo - reach, then step up
        let mut s = Fix128::ZERO;
        while c + s >= self.lo - reach {
            s = s - l;
        }
        while c + s < self.lo - reach {
            s = s + l;
        }
        while c + s < self.hi + reach {
            out.push(s);
            s = s + l;
        }
    }
}

impl FluidConfig {
    /// Particle mass that makes a simple cubic lattice of spacing `spacing` exactly
    /// `rest_density`: `rho_0 / sum_k W(|k| spacing)` over the lattice points within
    /// `kernel_radius` (the origin included).
    ///
    /// Returns `rest_density * spacing^3` when the sum is zero (a kernel radius of
    /// zero) or `spacing` is not positive.
    #[must_use]
    pub fn lattice_mass(rest_density: Fix128, kernel_radius: Fix128, spacing: Fix128) -> Fix128 {
        if spacing <= Fix128::ZERO {
            return rest_density * spacing * spacing * spacing;
        }
        let sum = lattice_sum(kernel_radius, spacing, |r_sq| poly6(r_sq, kernel_radius));
        if sum.is_zero() {
            rest_density * spacing * spacing * spacing
        } else {
            rest_density / sum
        }
    }
}

impl Default for FluidConfig {
    fn default() -> Self {
        let rest_density = Fix128::from_int(1000);
        let kernel_radius = Fix128::from_ratio(1, 5); // 0.2
        let rest_spacing = Fix128::from_ratio(1, 10); // h / 2
        Self {
            rest_density,
            kernel_radius,
            iterations: 10,
            substeps: 2,
            gravity: Vec3Fix::new(Fix128::ZERO, Fix128::from_int(-10), Fix128::ZERO),
            damping_rate: DampingRate::NONE,
            viscosity: Fix128::from_ratio(3, 10),
            vorticity_strength: Fix128::from_ratio(1, 1000),
            surface_tension: Fix128::from_ratio(1, 100),
            particle_mass: Self::lattice_mass(rest_density, kernel_radius, rest_spacing),
            relaxation: Fix128::ONE,
            rest_spacing,
            epsilon: Fix128::from_ratio(1, 100),
            artificial_pressure: Fix128::ZERO,
            periodic: [None; 3],
        }
    }
}

/// `sum_k f(|k|^2 spacing^2)` over the integer lattice points `k` with
/// `|k| spacing < radius` (the origin included).
fn lattice_sum(radius: Fix128, spacing: Fix128, f: impl Fn(Fix128) -> Fix128) -> Fix128 {
    if spacing <= Fix128::ZERO || radius <= Fix128::ZERO {
        return Fix128::ZERO;
    }
    let r_sq = radius * radius;
    let mut reach: i64 = 0;
    while Fix128::from_int(reach + 1) * spacing < radius {
        reach += 1;
    }
    let mut sum = Fix128::ZERO;
    for a in -reach..=reach {
        for b in -reach..=reach {
            for c in -reach..=reach {
                let d_sq = Fix128::from_int(a * a + b * b + c * c) * spacing * spacing;
                if d_sq < r_sq {
                    sum = sum + f(d_sq);
                }
            }
        }
    }
    sum
}

// ============================================================================
// SPH Kernels (Deterministic)
// ============================================================================

/// Poly6 kernel (density estimation)
#[inline(always)]
fn poly6(r_sq: Fix128, h: Fix128) -> Fix128 {
    let h_sq = h * h;
    if r_sq >= h_sq {
        return Fix128::ZERO;
    }
    let diff = h_sq - r_sq;
    // W = 315 / (64 * pi * h^9) * (h^2 - r^2)^3, normalised so that the integral over
    // the ball of radius h is 1 (before 1.2.x the 1/pi was omitted and every density
    // came out pi times too large)
    let h9 = h_sq * h_sq * h_sq * h_sq * h;
    let coeff = Fix128::from_ratio(315, 64) / (h9 * Fix128::PI);
    coeff * diff * diff * diff
}

/// Spiky kernel gradient magnitude (pressure)
#[inline(always)]
fn spiky_grad(r: Fix128, h: Fix128) -> Fix128 {
    if r >= h || r.is_zero() {
        return Fix128::ZERO;
    }
    let diff = h - r;
    // grad_W = -45 / (pi * h^6) * (h - r)^2
    let h6 = h * h * h * h * h * h;
    let coeff = Fix128::from_ratio(45, 1) / (h6 * Fix128::PI);
    -coeff * diff * diff
}

/// The poly6 kernel, for the boundary density maps
#[cfg(feature = "std")]
pub(crate) fn poly6_kernel(r_sq: Fix128, h: Fix128) -> Fix128 {
    poly6(r_sq, h)
}

/// The spiky kernel gradient magnitude, for the boundary density maps
#[cfg(feature = "std")]
pub(crate) fn spiky_grad_kernel(r: Fix128, h: Fix128) -> Fix128 {
    spiky_grad(r, h)
}

// ============================================================================
// Fluid Simulation
// ============================================================================

/// Position-Based Fluid simulation
#[repr(C, align(64))]
pub struct Fluid {
    /// Particle positions
    pub positions: Vec<Vec3Fix>,
    /// Predicted positions
    predicted: Vec<Vec3Fix>,
    /// Velocities
    pub velocities: Vec<Vec3Fix>,
    /// Per-particle density, read before the last correction of the constraint moved the
    /// particles
    pub densities: Vec<Fix128>,
    /// Per-particle lambda (constraint multiplier)
    lambdas: Vec<Fix128>,
    /// Spatial hash grid
    grid: SpatialGrid,
    /// Configuration
    pub config: FluidConfig,
    /// Cached reciprocal of `rest_density` to avoid repeated division in hot loops
    inv_rest_density: Fix128,
    /// Fixed boundary particles (Akinci et al. 2012): they add to the density and the
    /// constraint gradients of fluid particles near a wall but never move
    pub boundary: Vec<Vec3Fix>,
    /// The tank as a wall ([`Fluid::with_tank`]): an open-top box the particles are kept
    /// inside by a position constraint in every density iteration
    tank: Option<Tank>,
    /// `S_ref`: the constraint-gradient sum on the rest lattice
    reference_gradient_sq: Fix128,
    /// Force the boundary particles exerted on the fluid in the last substep
    boundary_force: Vec3Fix,
    /// Per boundary particle: the force it exerted on the fluid in the last substep
    boundary_forces: Vec<Vec3Fix>,
    /// Static solids given by their SDF, coupled through density maps
    /// (see [`crate::fluid_boundary_map`])
    #[cfg(feature = "std")]
    bodies: Vec<crate::fluid_boundary_map::FluidBody>,
    /// Per solid: the force the fluid exerted on it in the last substep
    body_forces: Vec<Vec3Fix>,
    /// Per particle and solid (`i * body_count + k`): the force the particle exerted on the
    /// solid in the last substep
    body_particle_forces: Vec<Vec3Fix>,
    /// Per solid: the impulse the fluid gave it over the last step
    body_impulses: Vec<Vec3Fix>,
    /// Per solid: the angular impulse the fluid gave it over the last step (about its
    /// body origin)
    body_angular_impulses: Vec<Vec3Fix>,
    /// Per solid: the friction of the last step
    body_frictions: Vec<BodyFriction>,
    /// Per solid: the ground resistance of the last step
    ground_drags: Vec<GroundDrag>,
    /// The largest number of connected pieces met in the last step, where they were counted
    pieces: Option<usize>,
    /// The impulse the fixed boundary particles gave the fluid over the last step
    wall_impulse: Vec3Fix,
    /// What each stage of the last step changed in `sum_i v_i`
    step_momentum: StepMomentum,
    /// `sum m dx x v` of the contact projections over the last step (N m s)
    contact_jump: Vec3Fix,
    /// The fluid pairs' angular momentum change over the last step (N m s)
    pair_angular: Vec3Fix,
    /// Particle centres still inside a density-map solid after the last substep's contact
    contact_left_inside: usize,
    /// One token per solid, made at the start of each step (`None` from the read
    /// that refused it on, for the rest of the step); scratch, reused
    #[cfg(feature = "std")]
    body_tokens: Vec<Option<crate::sdf_collider::CheckedReach>>,
    /// The first read-time refusal of the step, returned when the step ends
    #[cfg(feature = "std")]
    body_refusal: Option<FluidBodyRefusal>,
    /// Periodic images in the grid after the fluid and boundary entries: the entry they
    /// repeat and the shift (a sum of `±period` per periodic axis)
    images: Vec<(usize, Vec3Fix)>,
    /// Cells per axis of `grid`: starts at `INITIAL_GRID_DIM` and only grows (see
    /// `rebuild_grid`)
    grid_dim: usize,
    /// Largest `grid_dim` the grid grows to: `MAX_GRID_DIM`, or `INITIAL_GRID_DIM` to keep
    /// the initial grid (the reference of the sizing oracles)
    max_grid_dim: usize,
}

/// Cells per axis of a new fluid's neighbour grid (cell side = kernel radius, centred on
/// the origin)
const INITIAL_GRID_DIM: usize = 32;

/// Largest neighbour grid the fluid grows to (cells per axis): `128^3` cells, two `usize`
/// per cell; entries beyond it land in the border cells (still correct, see
/// [`SpatialGrid`])
const MAX_GRID_DIM: usize = 128;

impl Fluid {
    /// Create fluid with initial particle positions
    #[must_use]
    pub fn new(positions: Vec<Vec3Fix>, config: FluidConfig) -> Self {
        let n = positions.len();
        let grid_dim = INITIAL_GRID_DIM;
        let inv_rest_density = if config.rest_density.is_zero() {
            Fix128::ONE
        } else {
            Fix128::ONE / config.rest_density
        };
        let h = config.kernel_radius;
        let vol = config.particle_mass * inv_rest_density;
        let reference_gradient_sq = lattice_sum(h, config.rest_spacing, |r_sq| {
            if r_sq.is_zero() {
                Fix128::ZERO
            } else {
                let g = spiky_grad(r_sq.sqrt(), h);
                g * g
            }
        }) * vol
            * vol;

        Self {
            predicted: positions.clone(),
            velocities: vec![Vec3Fix::ZERO; n],
            densities: vec![Fix128::ZERO; n],
            lambdas: vec![Fix128::ZERO; n],
            grid: SpatialGrid::new(config.kernel_radius, grid_dim),
            positions,
            config,
            inv_rest_density,
            boundary: Vec::new(),
            tank: None,
            reference_gradient_sq,
            boundary_force: Vec3Fix::ZERO,
            boundary_forces: Vec::new(),
            #[cfg(feature = "std")]
            bodies: Vec::new(),
            body_forces: Vec::new(),
            body_particle_forces: Vec::new(),
            body_impulses: Vec::new(),
            body_angular_impulses: Vec::new(),
            body_frictions: Vec::new(),
            ground_drags: Vec::new(),
            pieces: None,
            wall_impulse: Vec3Fix::ZERO,
            step_momentum: StepMomentum::ZERO,
            contact_jump: Vec3Fix::ZERO,
            pair_angular: Vec3Fix::ZERO,
            contact_left_inside: 0,
            #[cfg(feature = "std")]
            body_tokens: Vec::new(),
            #[cfg(feature = "std")]
            body_refusal: None,
            images: Vec::new(),
            grid_dim,
            max_grid_dim: MAX_GRID_DIM,
        }
    }

    /// Add a static solid given by its SDF: its boundary density map is built over the box
    /// `[lo, hi]` (world space; it must contain every point within the kernel radius of the
    /// solid that fluid can reach) with grid step `rest_spacing / 4`. The solid then adds to
    /// the density and constraint gradient of nearby fluid particles, and the force the fluid
    /// exerts on it is read with [`Fluid::body_forces`] (see the MODEL of
    /// [`crate::fluid_boundary_map`]).
    ///
    /// # Errors
    ///
    /// As [`crate::fluid_boundary_map::BoundaryMap::from_sdf`]: the solid's
    /// field has walls ([`crate::sdf_collider::WalledFieldRefusal::Walled`],
    /// whatever its clearance: the density map skips grid nodes by the
    /// distance). `self` is consumed, so the fluid is dropped with the error.
    /// A field without walls ([`crate::sdf_collider::SdfField::walled`]
    /// false) is never refused here; walls it gains later are refused by
    /// [`Fluid::step`] when they have no positive clearance.
    #[cfg(feature = "std")]
    pub fn with_sdf_body(
        mut self,
        sdf: SdfCollider,
        lo: Vec3Fix,
        hi: Vec3Fix,
    ) -> Result<Self, crate::sdf_collider::WalledFieldRefusal> {
        let step = self.config.rest_spacing / Fix128::from_int(4);
        let map = crate::fluid_boundary_map::BoundaryMap::from_sdf(
            &sdf,
            lo,
            hi,
            step,
            self.config.rest_density,
            self.config.kernel_radius,
        )?;
        self.bodies
            .push(crate::fluid_boundary_map::FluidBody::new(sdf, map));
        Ok(self)
    }

    /// Force (N) the fluid exerted on each solid added with [`Fluid::with_sdf_body`] during
    /// the last substep, in the order they were added. Their sum is minus the solids' part of
    /// [`Fluid::boundary_force`]. Empty before the first step.
    #[must_use]
    pub fn body_forces(&self) -> &[Vec3Fix] {
        &self.body_forces
    }

    /// Force (N) each particle exerted on each solid added with [`Fluid::with_sdf_body`]
    /// during the last substep (density map and contact), at index `i * body_count() + k`
    /// for particle `i` and solid `k`; summed over the particles it is
    /// [`Fluid::body_forces`] up to rounding. Empty before the first step.
    #[must_use]
    pub fn body_particle_forces(&self) -> &[Vec3Fix] {
        &self.body_particle_forces
    }

    /// Add a solid that moves with a rigid body: its SDF is given in the body frame and its
    /// boundary density map is built once over the body-frame box `[lo, hi]` (the SDF's
    /// bounds plus the kernel radius). Each step reads it at the pose set with
    /// [`Fluid::set_body_frame`] (see [`crate::fluid_boundary_map::BodyFrame`]); it starts
    /// at the world origin, at rest.
    ///
    /// # Errors
    ///
    /// [`MovingBodyRefusal::ColliderPose`] when the collider carries a pose of its own
    /// (position not zero, rotation not the identity or scale not one): the body pose is
    /// the only transform of a moving solid. [`MovingBodyRefusal::Walled`] when its field
    /// has walls (as [`Fluid::with_sdf_body`]). Nothing is added on a refusal.
    #[cfg(feature = "std")]
    pub fn with_body_in_frame(
        mut self,
        sdf: SdfCollider,
        lo: Vec3Fix,
        hi: Vec3Fix,
    ) -> Result<Self, MovingBodyRefusal> {
        self.add_body_in_frame(sdf, lo, hi)?;
        Ok(self)
    }

    /// [`Fluid::with_body_in_frame`] on a fluid in place; nothing changes on a refusal.
    ///
    /// # Errors
    ///
    /// [`MovingBodyRefusal::ColliderPose`] and [`MovingBodyRefusal::Walled`] as for
    /// [`Fluid::with_body_in_frame`].
    #[cfg(feature = "std")]
    pub fn add_body_in_frame(
        &mut self,
        sdf: SdfCollider,
        lo: Vec3Fix,
        hi: Vec3Fix,
    ) -> Result<(), MovingBodyRefusal> {
        if sdf.position != Vec3Fix::ZERO
            || sdf.rotation != crate::math::QuatFix::IDENTITY
            || sdf.scale != Fix128::ONE
        {
            return Err(MovingBodyRefusal::ColliderPose);
        }
        let step = self.config.rest_spacing / Fix128::from_int(4);
        let map = crate::fluid_boundary_map::BoundaryMap::from_sdf(
            &sdf,
            lo,
            hi,
            step,
            self.config.rest_density,
            self.config.kernel_radius,
        )
        .map_err(MovingBodyRefusal::Walled)?;
        self.bodies
            .push(crate::fluid_boundary_map::FluidBody::in_frame(
                sdf,
                map,
                crate::fluid_boundary_map::BodyFrame::AT_ORIGIN,
            ));
        Ok(())
    }

    /// Remove solid `k` (the later solids move down by one); `false` (nothing changed) for
    /// `k` out of range. The forces and impulses of the last step are cleared.
    #[cfg(feature = "std")]
    pub fn remove_body(&mut self, k: usize) -> bool {
        if k >= self.bodies.len() {
            return false;
        }
        self.bodies.remove(k);
        self.body_forces.clear();
        self.body_particle_forces.clear();
        self.body_impulses.clear();
        self.body_angular_impulses.clear();
        self.body_frictions.clear();
        self.ground_drags.clear();
        true
    }

    /// Set the Coulomb friction between the fluid and solid `k`
    /// ([`FrictionCoefficient::NONE`] for a solid just added); `false` (nothing changed) for
    /// `k` out of range. The coefficient stays with its solid when another one is removed.
    /// See "friction at the solids" in the module MODEL for the law and its limits.
    #[cfg(feature = "std")]
    pub fn set_body_friction(&mut self, k: usize, friction: FrictionCoefficient) -> bool {
        self.bodies.get_mut(k).is_some_and(|b| {
            b.set_friction(friction);
            true
        })
    }

    /// The friction of solid `k`; `None` for `k` out of range
    #[cfg(feature = "std")]
    #[must_use]
    pub fn body_friction(&self, k: usize) -> Option<FrictionCoefficient> {
        self.bodies.get(k).map(|b| b.friction())
    }

    /// Set the resistance of solid `k` to a piece of fluid sliding on it as a whole
    /// ([`GroundResistance::NONE`] for a solid just added); `false` (nothing changed) for `k`
    /// out of range. The value stays with its solid when another one is removed. See "ground
    /// resistance" in the module MODEL for the law and its limits.
    ///
    /// - Each connected piece is slowed as one body. Two bodies that touch are one piece. A
    ///   pool, a tank or a stream is one large piece and the wrong use: a wave in it is slowed
    ///   as a whole.
    /// - A drop is a piece of its own only from the kernel radius on. Nearer than that it is
    ///   slowed with the body it left, also in the air.
    /// - A caller who gives the impulse to a solid that moves freely (mass `S`, fluid `M`)
    ///   gains no energy only while `rate * dt * (1 + M / S)` is at most 2, `dt` the substep.
    #[cfg(feature = "std")]
    pub fn set_ground_resistance(&mut self, k: usize, resistance: GroundResistance) -> bool {
        self.bodies.get_mut(k).is_some_and(|b| {
            b.set_resistance(resistance);
            true
        })
    }

    /// The ground resistance of solid `k`; `None` for `k` out of range
    #[cfg(feature = "std")]
    #[must_use]
    pub fn ground_resistance(&self, k: usize) -> Option<GroundResistance> {
        self.bodies.get(k).map(|b| b.resistance())
    }

    /// Set the pose and velocity of solid `k` added with [`Fluid::with_body_in_frame`];
    /// `false` (nothing changed) for a solid out of range or a static one
    #[cfg(feature = "std")]
    pub fn set_body_frame(
        &mut self,
        k: usize,
        frame: crate::fluid_boundary_map::BodyFrame,
    ) -> bool {
        self.bodies.get_mut(k).is_some_and(|b| b.set_frame(frame))
    }

    /// Impulse (N s) the fluid gave each solid over the last call of [`Fluid::step`] or
    /// [`Fluid::step_with_sdf`]: the sum over its substeps of [`Fluid::body_forces`] times
    /// the substep width. Empty before the first step.
    #[must_use]
    pub fn body_impulses(&self) -> &[Vec3Fix] {
        &self.body_impulses
    }

    /// Angular impulse (N m s) the fluid gave each solid over the last step, about the
    /// solid's body origin (the world origin for a static solid). Each part is taken at the
    /// position where it changed the particle's velocity, so that with
    /// [`Fluid::contact_jump`] the angular momentum of the fluid and the solids closes
    /// exactly (up to rounding): a density-map correction with the particle at the start of
    /// the substep (`(x_k - x_body) x f_ik` times the substep width; the substep's velocity
    /// is `(x_{k+1} - x_k) / dt`, so `x_{k+1} x v_{k+1} - x_k x v_k = x_k x (v_{k+1} - v_k)`),
    /// and a contact push with the particle where the contact found it, before its
    /// projection. Empty before the first step.
    #[must_use]
    pub fn body_angular_impulses(&self) -> &[Vec3Fix] {
        &self.body_angular_impulses
    }

    /// Per solid: the friction impulse on it over the last step and the normal push that
    /// bounded it, both zero for a solid with [`FrictionCoefficient::NONE`]. The impulse is
    /// part of [`Fluid::body_impulses`]. Empty before the first step.
    #[must_use]
    pub fn body_friction_impulses(&self) -> &[BodyFriction] {
        &self.body_frictions
    }

    /// Per solid: what the ground resistance did over the last step, zero for a solid with
    /// [`GroundResistance::NONE`]. The impulse is part of [`Fluid::body_impulses`]. Empty
    /// before the first step.
    #[must_use]
    pub fn ground_resistance_impulses(&self) -> &[GroundDrag] {
        &self.ground_drags
    }

    /// The largest number of connected pieces the ground resistance met in a substep of the
    /// last step. `None` where it did not count: no solid with a resistance pushed on the
    /// fluid, as in the air. `None` does not mean one piece; [`Fluid::count_pieces`] answers
    /// at any time.
    #[must_use]
    pub fn pieces(&self) -> Option<usize> {
        self.pieces
    }

    /// The number of connected pieces at the places as they stand, counted when asked: two
    /// particles nearer than the kernel radius are connected, across a periodic face too, and
    /// so are those joined through others. A single particle is a piece; solids and boundary
    /// particles join nothing. 0 without particles.
    #[must_use]
    pub fn count_pieces(&self) -> usize {
        let n = self.particle_count();
        let h = self.config.kernel_radius;
        let mut pieces = Pieces::apart(n);
        if h <= Fix128::ZERO {
            return n;
        }
        let h_sq = h * h;
        // every particle inside the periodic ranges, and its copies within `h` outside them
        let mut at: Vec<(Vec3Fix, usize)> = Vec::with_capacity(n);
        for (i, p) in self.positions.iter().enumerate() {
            let mut copies = vec![self.home(*p)];
            for (axis, range) in self.config.periodic.iter().enumerate() {
                let Some(range) = *range else { continue };
                let l = range.hi - range.lo;
                for c in 0..copies.len() {
                    for step in [l, -l] {
                        let mut copy = copies[c];
                        loop {
                            let x = axis_of(copy, axis) + step;
                            if x <= range.lo - h || x >= range.hi + h {
                                break;
                            }
                            set_axis(&mut copy, axis, x);
                            copies.push(copy);
                        }
                    }
                }
            }
            at.extend(copies.into_iter().map(|c| (c, i)));
        }
        at.sort_unstable_by_key(|(p, i)| (p.x, *i));
        for (a, (p, i)) in at.iter().enumerate() {
            for (q, j) in &at[a + 1..] {
                let d = *q - *p;
                if d.x >= h {
                    break;
                }
                if d.y.abs() < h && d.z.abs() < h && d.length_squared() < h_sq {
                    pieces.join(*i, *j);
                }
            }
        }
        pieces.count()
    }

    /// Impulse (N s) the fixed boundary particles gave the fluid over the last step: the
    /// sum over its substeps of the entries of [`Fluid::boundary_forces`] times the substep
    /// width
    #[must_use]
    pub fn wall_impulse(&self) -> Vec3Fix {
        self.wall_impulse
    }

    /// What each stage of the last step changed in `sum_i v_i` (see [`StepMomentum`])
    #[must_use]
    pub fn step_momentum(&self) -> StepMomentum {
        self.step_momentum
    }

    /// The angular momentum (N m s) the contact projections changed over the last step
    /// without a force: a contact moves a particle by `dx` (onto the solid's surface) and
    /// sets its velocity to `v`, which changes `m x cross v` by `m dx cross v` beyond the
    /// push's own angular impulse (`(x + dx) x (v0 + dv) - x x v0 = x x dv + dx x v`). It
    /// does not depend on the point the angular momentum is taken about.
    #[must_use]
    pub fn contact_jump(&self) -> Vec3Fix {
        self.contact_jump
    }

    /// The angular momentum (N m s) the fluid's own pairs changed over the last step. A
    /// pair's correction is central along the pair's predicted positions, while a
    /// substep's velocity is `(x_{k+1} - x_k) / dt`, so its angular momentum changes by
    /// `sum_i x_k,i x m dv_i` with `x_k` the position at the substep's start (the identity
    /// `x_{k+1} x v_{k+1} - x_k x v_k = x_k x (v_{k+1} - v_k)`); over a pair `(i, j)` that is
    /// `(x_k,i - x_k,j) x m dp_ij / dt`, not 0 when the pair moves apart from its predicted
    /// direction. Summed here from each particle's fluid-pair correction, each iteration
    /// and substep (wall pairs are the walls' term, not this one).
    #[must_use]
    pub fn pair_angular(&self) -> Vec3Fix {
        self.pair_angular
    }

    /// Particle centres still inside a solid added with [`Fluid::with_sdf_body`] after the
    /// contact of the last substep: the contact repeats its passes until no centre is inside,
    /// at most a fixed number of times, and this is 0 unless that cap ran out
    #[must_use]
    pub fn contact_left_inside(&self) -> usize {
        self.contact_left_inside
    }

    /// Number of solids added with [`Fluid::with_sdf_body`]
    #[must_use]
    pub fn body_count(&self) -> usize {
        #[cfg(feature = "std")]
        {
            self.bodies.len()
        }
        #[cfg(not(feature = "std"))]
        {
            0
        }
    }

    /// `rho_B` and `grad rho_B` of every solid at `p`, appended to `out`
    #[allow(
        unused_variables,
        reason = "the arguments are read only with feature `std`, which holds the solids"
    )]
    fn sample_bodies(&self, p: Vec3Fix, out: &mut Vec<(Fix128, Vec3Fix)>) {
        #[cfg(feature = "std")]
        for body in &self.bodies {
            out.push(body.sample_world(p));
        }
    }

    /// Unit outward normal of solid `k` at `p`, read through the solid's token
    /// (see [`Self::checked_body_read`]): `None` for a solid refused earlier in
    /// the step or at this read
    #[allow(
        unused_variables,
        reason = "the arguments are read only with feature `std`, which holds the solids"
    )]
    fn checked_body_normal(&mut self, k: usize, p: Vec3Fix) -> Option<Vec3Fix> {
        #[cfg(feature = "std")]
        {
            self.checked_body_read(k)
                .then(|| self.bodies[k].normal_world_read(p))
        }
        #[cfg(not(feature = "std"))]
        {
            None
        }
    }

    /// The share of `total` that solid `b` takes when two solids are near a particle (see
    /// [`crate::fluid_boundary_map::split_two`]); `None` keeps each solid's own push
    #[allow(
        unused_variables,
        reason = "the arguments are read only with feature `std`, which holds the solids"
    )]
    fn split_pair(total: Vec3Fix, n_a: Vec3Fix, n_b: Vec3Fix, share_b: Fix128) -> Option<Vec3Fix> {
        #[cfg(feature = "std")]
        {
            crate::fluid_boundary_map::split_two(total, n_a, n_b, share_b)
        }
        #[cfg(not(feature = "std"))]
        {
            None
        }
    }

    /// Force (N) the boundary particles exerted on the fluid during the last substep:
    /// `sum_i m (dx_i) / dt^2` over the constraint corrections. Fluid-fluid corrections
    /// are pairwise antisymmetric and cancel, so only the wall terms remain; for fluid at
    /// rest in a box this is the floor reaction, `-M g` (the integral of `rho g h` over
    /// the floor). Zero before the first step.
    #[must_use]
    pub fn boundary_force(&self) -> Vec3Fix {
        self.boundary_force
    }

    /// Force (N) each boundary particle exerted on the fluid during the last substep,
    /// in the order of [`Fluid::boundary`]: `sum_i m (dx_i from that particle) / dt^2`.
    /// Summing a wall's entries gives the pressure force on that wall (for fluid at rest,
    /// `1/2 rho g H^2 D` on a side wall of depth `D`); the sum over all entries is
    /// [`Fluid::boundary_force`] up to rounding. Empty before the first step.
    #[must_use]
    pub fn boundary_forces(&self) -> &[Vec3Fix] {
        &self.boundary_forces
    }

    /// Keep the water inside the open-top box `[min, max]` (the top face at `max.y` is
    /// open): in every density iteration each predicted position outside the box is moved
    /// back onto it (see [`Tank`]). The boundary particles stay as they are: they give the
    /// density support at the walls, the tank stops passage. Refused (`None`) when a side
    /// is not positive.
    #[must_use]
    pub fn with_tank(mut self, min: Vec3Fix, max: Vec3Fix) -> Option<Self> {
        self.tank = Some(Tank::new(min, max)?);
        Some(self)
    }

    /// The tank set by [`Fluid::with_tank`]
    #[must_use]
    pub fn tank(&self) -> Option<Tank> {
        self.tank
    }

    /// Replace the fixed boundary particles (see [`Fluid::box_boundary`])
    #[must_use]
    pub fn with_boundary(mut self, boundary: Vec<Vec3Fix>) -> Self {
        self.boundary = boundary;
        self
    }

    /// The number of lattice cells of size `spacing` that fits `[lo, hi]` best: the `k >= 0`
    /// whose `k * spacing` is nearest to `hi - lo`, exact in `Fix128`.
    ///
    /// The remainder `r = (hi - lo) - k * spacing` lies in `(-spacing/2, spacing/2]`: a tie
    /// (`r = spacing/2` exactly) takes the lower `k`. A side meant as a whole number of
    /// spacings whose spacing is not exact in `Fix128` (`0.55 / 11` is not) counts that
    /// whole number here, a few units of `2^-64` over or under, where counting the cells
    /// that fit (`k * spacing <= hi - lo`) can lose one. [`Fluid::box_boundary`] counts its
    /// cells with this; a fluid lattice meant to fill the same box should count its rows
    /// with it too, so both see the same cells. Returns 0 when `spacing` is not positive
    /// or `hi < lo`.
    #[must_use]
    pub fn lattice_cells(lo: Fix128, hi: Fix128, spacing: Fix128) -> i64 {
        Self::lattice_cells_up_to(lo, hi, spacing, i64::MAX).unwrap_or(i64::MAX)
    }

    /// [`Fluid::lattice_cells`], or `None` as soon as the count passes `limit`: the count
    /// takes one step per cell, so a caller with a bound on the cells it can use stops it
    /// there instead of counting a side of any length.
    #[must_use]
    pub fn lattice_cells_up_to(lo: Fix128, hi: Fix128, spacing: Fix128, limit: i64) -> Option<i64> {
        // `spacing <= 0` is the refusal (the count below would never stop); `hi < lo` is
        // only a fast path: no whole spacing fits and the remainder is negative, so the
        // count below is 0 as well
        if spacing <= Fix128::ZERO || hi < lo {
            return Some(0);
        }
        let mut k: i64 = 0;
        while lo + Fix128::from_int(k + 1) * spacing <= hi {
            k += 1;
            // the cell past `k` may still be counted below (the remainder rounds up), so
            // stop one past the limit
            if k > limit {
                return None;
            }
        }
        let r = hi - (lo + Fix128::from_int(k) * spacing);
        let k = if r + r > spacing { k + 1 } else { k };
        (k <= limit).then_some(k)
    }

    /// The number of particles [`Fluid::box_boundary`] lays for these arguments, from the
    /// cell counts without laying any: `(nx + 2l)(ny + l)(nz + 2l) - nx ny nz` (the lattice
    /// around the box from `-l` to `n + l` across, `-l` to `ny` up, less the box's own
    /// cells). `None` when it passes `limit`: a side with more cells than `limit` is refused
    /// before the product, since the floor's shell alone has more points than that side
    /// has cells, and the product is taken with checked integers.
    #[must_use]
    pub fn box_boundary_count(
        min: Vec3Fix,
        max: Vec3Fix,
        spacing: Fix128,
        layers: usize,
        limit: usize,
    ) -> Option<usize> {
        if spacing <= Fix128::ZERO || layers == 0 || min.x > max.x || min.y > max.y || min.z > max.z
        {
            return Some(0);
        }
        let side = i64::try_from(limit).unwrap_or(i64::MAX);
        let cells = |lo, hi| {
            Self::lattice_cells_up_to(lo, hi, spacing, side).and_then(|c| usize::try_from(c).ok())
        };
        let (nx, ny, nz) = (
            cells(min.x, max.x)?,
            cells(min.y, max.y)?,
            cells(min.z, max.z)?,
        );
        let l = layers;
        let outer = nx
            .checked_add(l.checked_mul(2)?)?
            .checked_mul(ny.checked_add(l)?)?
            .checked_mul(nz.checked_add(l.checked_mul(2)?)?)?;
        let count = outer - nx * ny * nz;
        (count <= limit).then_some(count)
    }

    /// Boundary particles for an open-topped box `[min, max]` filled on the lattice
    /// `min + (i + 1/2) spacing`: `layers` shells of lattice points outside the box on
    /// the floor and the four walls (no lid).
    ///
    /// Each axis has [`Fluid::lattice_cells`] cells. Shell `m` of every face lies
    /// `(m + 1/2) spacing` outside that face for any box: the shells beyond `max.x` and
    /// `max.z` are laid from `max` when the side is not a whole number of spacings (when it
    /// is, `min + n * spacing == max` and the lattice from `min` is kept bit for bit). Fluid
    /// placed flush against any face (first row half a spacing inside it) therefore meets the
    /// boundary at a gap of exactly one spacing. On a side with remainder `r` (see
    /// [`Fluid::lattice_cells`]) the floor's and the other walls' own lattice has one step
    /// of `spacing + r`, in `(spacing/2, 3 spacing/2]`, between its last column and the first
    /// shell beyond `max`. The walls end at their top row, `min.y + (ny - 1/2) spacing`,
    /// which is `r_y + spacing/2` below `max.y`: no point lies at or above `max.y`.
    ///
    /// Returns no particles when `spacing` is not positive, `layers` is zero or the box
    /// is inverted on some axis.
    #[must_use]
    pub fn box_boundary(
        min: Vec3Fix,
        max: Vec3Fix,
        spacing: Fix128,
        layers: usize,
    ) -> Vec<Vec3Fix> {
        let mut out = Vec::new();
        // `layers == 0` is only a fast path: with no shells every lattice point below is
        // inside the box and none is laid
        if spacing <= Fix128::ZERO || layers == 0 || min.x > max.x || min.y > max.y || min.z > max.z
        {
            return out;
        }
        let (nx, ny, nz) = (
            Self::lattice_cells(min.x, max.x, spacing),
            Self::lattice_cells(min.y, max.y, spacing),
            Self::lattice_cells(min.z, max.z, spacing),
        );
        let l = layers as i64;
        let half = Fix128::from_ratio(1, 2);
        let at = |o: Fix128, i: i64| o + (Fix128::from_int(i) + half) * spacing;
        // shells beyond `hi` are laid from `hi` unless the side is a whole number of spacings
        let along = |lo: Fix128, hi: Fix128, n: i64, i: i64| {
            if i >= n && lo + Fix128::from_int(n) * spacing != hi {
                at(hi, i - n)
            } else {
                at(lo, i)
            }
        };
        for i in -l..nx + l {
            for j in -l..ny {
                for k in -l..nz + l {
                    let inside = (0..nx).contains(&i) && j >= 0 && (0..nz).contains(&k);
                    if !inside {
                        out.push(Vec3Fix::new(
                            along(min.x, max.x, nx, i),
                            at(min.y, j),
                            along(min.z, max.z, nz, k),
                        ));
                    }
                }
            }
        }
        out
    }

    /// Create a block of fluid particles on a regular lattice
    ///
    /// Particles sit at `min + (i, j, k) * spacing` for every lattice point not beyond `max`
    /// (a point exactly on `max` is included), ordered x-major (x outer loop, z inner).
    /// The rows are counted by what fits (`k * spacing <= max - min`), not by
    /// [`Fluid::lattice_cells`]: a side meant as a whole number of spacings whose spacing is
    /// not exact in `Fix128` can get one row less than [`Fluid::box_boundary`] lays cells for.
    /// An inverted box (`min > max` on some axis) yields no particles.
    ///
    /// # Panics
    ///
    /// Panics if `spacing` is not strictly positive: a zero or negative step never leaves
    /// the `<= max` loop and would exhaust memory.
    #[must_use]
    pub fn new_block(min: Vec3Fix, max: Vec3Fix, spacing: Fix128, config: FluidConfig) -> Self {
        assert!(
            spacing > Fix128::ZERO,
            "Fluid::new_block: spacing must be strictly positive"
        );
        let mut positions = Vec::new();

        let mut x = min.x;
        while x <= max.x {
            let mut y = min.y;
            while y <= max.y {
                let mut z = min.z;
                while z <= max.z {
                    positions.push(Vec3Fix::new(x, y, z));
                    z = z + spacing;
                }
                y = y + spacing;
            }
            x = x + spacing;
        }

        Self::new(positions, config)
    }

    /// Number of particles
    #[inline(always)]
    #[must_use]
    pub fn particle_count(&self) -> usize {
        self.positions.len()
    }

    /// Step fluid simulation
    ///
    /// # Errors
    ///
    /// [`FluidBodyRefusal`] for a solid ([`Fluid::with_sdf_body`],
    /// [`Fluid::with_body_in_frame`]) whose field has walls and no positive
    /// clearance: a centre is a point read and moved back by the distance it
    /// reads (reach 0). The solids are checked at the start of the step, before
    /// anything is written, and refused there with nothing changed. Each read of
    /// a solid's field checks the solid again (a field answers through `&self`
    /// and may change its walls at any time): the contact of a particle, and the
    /// normal read where two solids share a particle's density push. A solid
    /// refused at a read is read no further for the rest of the step (no contact,
    /// and a pair it is in is not split: each solid takes its own push), the step
    /// finishes, and the first such refusal is returned. The state is then a
    /// whole step in which that solid's reads stopped at that read (its density
    /// map, built when it was added, still applies). A fluid without solids is
    /// never refused.
    ///
    /// [`FluidStepRefusal::NonPositiveDt`] for `dt <= 0`, before anything is
    /// written: a step goes forward in time, and with a damping rate a negative
    /// `dt` would scale the velocities by `exp(+k |dt|)`, adding energy.
    ///
    /// With a tank ([`Fluid::with_tank`]) the step leaves every centre inside it. The
    /// refusal does not report a centre outside the tank: a caller stepping the water on
    /// its own reads [`Fluid::escaped`] after the step, which must be 0 (the world's
    /// resident does, and faults otherwise).
    pub fn step(&mut self, dt: Fix128) -> Result<(), FluidStepRefusal> {
        if dt <= Fix128::ZERO {
            return Err(FluidStepRefusal::NonPositiveDt(dt));
        }
        #[cfg(feature = "std")]
        self.check_solids().map_err(FluidStepRefusal::Body)?;
        let substep_dt = dt / Fix128::from_int(self.config.substeps as i64);
        self.begin_step();
        for _ in 0..self.config.substeps {
            self.substep(substep_dt);
        }
        self.apply_frame_damping(dt);
        self.solids_result().map_err(FluidStepRefusal::Body)
    }

    /// The first solid (in the order they were added) whose field would be
    /// refused by [`Fluid::step`] now; nothing is written. A caller that writes
    /// before it steps (a participant setting the body frames) checks this first.
    ///
    /// # Errors
    ///
    /// As the start of [`Fluid::step`].
    pub fn check_solids_refusal(&self) -> Result<(), FluidBodyRefusal> {
        #[cfg(feature = "std")]
        for (body, b) in self.bodies.iter().enumerate() {
            if let Err(refusal) = crate::sdf_collider::checked_reach_of(b.sdf(), 0.0) {
                return Err(FluidBodyRefusal { body, refusal });
            }
        }
        Ok(())
    }

    /// The step-start check: one token per solid, or the first refusal (only
    /// the scratch tokens are written)
    #[cfg(feature = "std")]
    fn check_solids(&mut self) -> Result<(), FluidBodyRefusal> {
        self.body_tokens.clear();
        self.body_refusal = None;
        for (body, b) in self.bodies.iter().enumerate() {
            match crate::sdf_collider::checked_reach_of(b.sdf(), 0.0) {
                Ok(token) => self.body_tokens.push(Some(token)),
                Err(refusal) => {
                    self.body_tokens.clear();
                    return Err(FluidBodyRefusal { body, refusal });
                }
            }
        }
        Ok(())
    }

    /// The first read-time refusal of the step that just ended, if any
    fn solids_result(&mut self) -> Result<(), FluidBodyRefusal> {
        #[cfg(feature = "std")]
        if let Some(refusal) = self.body_refusal.take() {
            return Err(refusal);
        }
        Ok(())
    }

    /// Step with SDF boundary
    ///
    /// # Errors
    ///
    /// A collider whose field has walls and no positive clearance (times its
    /// scale), [`FluidSdfStepRefusal::Collider`] with
    /// [`crate::sdf_collider::WalledFieldRefusal::NoClearance`]: each particle
    /// (a point) reads the field at its position and is moved back by the
    /// distance it reads (reach 0). The fluid's own solids are refused as in
    /// [`Fluid::step`] ([`FluidSdfStepRefusal::Body`]).
    ///
    /// Both are checked at the start, before anything is written, and again
    /// right before each read (a field answers through `&self` and may change
    /// its walls at any time). A refusal at a read comes after the step has
    /// written: the collider or solid is read no further, the step finishes
    /// without its contacts, and the first refusal is returned. When a
    /// collider and a solid are both refused during one step, the collider's
    /// is returned; the solid's is not kept for the next step, whose start
    /// checks the solids again.
    #[cfg(feature = "std")]
    pub fn step_with_sdf(
        &mut self,
        dt: Fix128,
        sdf_colliders: &[SdfCollider],
    ) -> Result<(), FluidSdfStepRefusal> {
        if dt <= Fix128::ZERO {
            return Err(FluidSdfStepRefusal::NonPositiveDt(dt));
        }
        if let Some(refusal) = crate::sdf_collider::colliders_reach_refusal(sdf_colliders, 0.0) {
            return Err(FluidSdfStepRefusal::Collider(refusal));
        }
        self.check_solids().map_err(FluidSdfStepRefusal::Body)?;
        let substep_dt = dt / Fix128::from_int(self.config.substeps as i64);
        self.begin_step();
        let mut reads = crate::sdf_collider::StepReads::new(sdf_colliders.len());
        for _ in 0..self.config.substeps {
            self.substep(substep_dt);
            let before = sum_of(&self.velocities);
            self.resolve_sdf_boundary(sdf_colliders, &mut reads);
            self.hold_in_tank();
            self.step_momentum.colliders =
                self.step_momentum.colliders + (sum_of(&self.velocities) - before);
        }
        self.apply_frame_damping(dt);
        // a solid's refusal left behind a collider's is cleared by the next
        // step's start check
        reads.finish().map_err(FluidSdfStepRefusal::Collider)?;
        self.solids_result().map_err(FluidSdfStepRefusal::Body)
    }

    /// Zero the impulses and stage sums that one step accumulates
    fn begin_step(&mut self) {
        let n_bodies = self.body_count();
        self.body_impulses.clear();
        self.body_impulses.resize(n_bodies, Vec3Fix::ZERO);
        self.body_angular_impulses.clear();
        self.body_angular_impulses.resize(n_bodies, Vec3Fix::ZERO);
        self.body_frictions.clear();
        self.body_frictions.resize(n_bodies, BodyFriction::ZERO);
        self.ground_drags.clear();
        self.ground_drags.resize(n_bodies, GroundDrag::ZERO);
        self.pieces = None;
        self.wall_impulse = Vec3Fix::ZERO;
        self.step_momentum = StepMomentum::ZERO;
        self.contact_jump = Vec3Fix::ZERO;
        self.pair_angular = Vec3Fix::ZERO;
    }

    /// Add this substep's forces on the solids and from the walls, times `dt`, to the
    /// step's impulses
    fn accumulate_impulses(&mut self, dt: Fix128) {
        for f in &self.boundary_forces {
            self.wall_impulse = self.wall_impulse + *f * dt;
        }
        let n_bodies = self.body_forces.len();
        self.body_impulses.resize(n_bodies, Vec3Fix::ZERO);
        self.body_angular_impulses.resize(n_bodies, Vec3Fix::ZERO);
        for k in 0..n_bodies {
            self.body_impulses[k] = self.body_impulses[k] + self.body_forces[k] * dt;
        }
    }

    /// Add this substep's angular impulse of the density-map corrections on the solids,
    /// with each particle at its position at the start of the substep (called before the
    /// positions are updated; see [`Fluid::body_angular_impulses`])
    fn accumulate_density_torques(&mut self, dt: Fix128) {
        let n_bodies = self.body_forces.len();
        self.body_angular_impulses.resize(n_bodies, Vec3Fix::ZERO);
        for k in 0..n_bodies {
            let origin = self.body_origin(k);
            let mut torque = Vec3Fix::ZERO;
            for (i, x) in self.positions.iter().enumerate() {
                let f = self.body_particle_forces[i * n_bodies + k];
                if f != Vec3Fix::ZERO {
                    torque = torque + (*x - origin).cross(f);
                }
            }
            self.body_angular_impulses[k] = self.body_angular_impulses[k] + torque * dt;
        }
    }

    /// The point the angular impulse on solid `k` is taken about
    #[allow(
        unused_variables,
        reason = "the arguments are read only with feature `std`, which holds the solids"
    )]
    fn body_origin(&self, k: usize) -> Vec3Fix {
        #[cfg(feature = "std")]
        {
            self.bodies
                .get(k)
                .and_then(|b| b.frame())
                .map_or(Vec3Fix::ZERO, |f| f.position)
        }
        #[cfg(not(feature = "std"))]
        {
            Vec3Fix::ZERO
        }
    }

    /// The spatial grid on the predicted fluid positions and the fixed boundary particles
    fn rebuild_grid(&mut self) {
        let n = self.particle_count();
        let base_count = n + self.boundary.len();
        self.images.clear();
        if self.config.periodic.iter().any(Option::is_some) {
            let h = self.config.kernel_radius;
            // per axis, every shift by a whole number of periods that brings the entry
            // within h of the range (the unshifted copy included; an open axis has only
            // that one); every combination other than the unshifted one is an image, so a
            // particle inside the range finds every copy within its kernel radius, its own
            // included when the period is shorter than h
            let mut shifts: [Vec<Fix128>; 3] = [Vec::new(), Vec::new(), Vec::new()];
            for e in 0..base_count {
                let p = self.predicted_point(e);
                for (axis, slot) in shifts.iter_mut().enumerate() {
                    match self.config.periodic[axis] {
                        Some(range) => range.shifts_within(axis_of(p, axis), h, slot),
                        None => {
                            slot.clear();
                            slot.push(Fix128::ZERO);
                        }
                    }
                }
                for &sx in &shifts[0] {
                    for &sy in &shifts[1] {
                        for &sz in &shifts[2] {
                            if sx.is_zero() && sy.is_zero() && sz.is_zero() {
                                continue;
                            }
                            self.images.push((e, Vec3Fix::new(sx, sy, sz)));
                        }
                    }
                }
            }
        }
        self.fit_grid();
        self.grid.clear();
        for i in 0..n {
            self.grid.insert(i, self.predicted[i]);
        }
        for (k, b) in self.boundary.iter().enumerate() {
            self.grid.insert(n + k, *b);
        }
        for k in 0..self.images.len() {
            let e = base_count + k;
            self.grid.insert(e, self.predicted_point(e));
        }
        self.grid.build();
    }

    /// Grow the neighbour grid so that every entry (fluid, boundary and periodic images)
    /// has its own cell: with cell side `h` and `grid_dim = 2 m` cells centred on the
    /// origin, the cell of `x` is `floor(x / h) + m` ([`SpatialGrid`], half-open cells
    /// `[k h, (k + 1) h)`), so `m` must satisfy `-m <= floor(x / h) <= m - 1` on every axis.
    /// Entries beyond `max_grid_dim / 2` cells from the origin keep the border cell (a
    /// single stray particle does not make the grid unbounded). Only grows: a grid that
    /// fits stays as it is.
    fn fit_grid(&mut self) {
        let h = self.config.kernel_radius;
        if h <= Fix128::ZERO {
            return;
        }
        let cap = (self.max_grid_dim / 2) as i64;
        let limit = h * Fix128::from_int(cap);
        let inv = Fix128::ONE / h;
        let mut m = (self.grid_dim / 2) as i64;
        let n = self.particle_count();
        let entries = n + self.boundary.len() + self.images.len();
        for e in 0..entries {
            let p = self.predicted_point(e);
            for x in [p.x, p.y, p.z] {
                if x >= limit || x < -limit {
                    m = cap;
                } else {
                    let c = (x * inv).hi;
                    m = m.max(c + 1).max(-c);
                }
            }
            if m >= cap {
                break;
            }
        }
        let dim = (2 * m.min(cap)) as usize;
        if dim > self.grid_dim {
            self.grid_dim = dim;
            self.grid = SpatialGrid::new(h, dim);
        }
    }

    /// Single substep
    fn substep(&mut self, dt: Fix128) {
        let n = self.particle_count();
        let h = self.config.kernel_radius;
        let h_sq = h * h;
        let vol = self.particle_volume();

        let mut neighbors_buf = Vec::new();
        let mut body_buf: Vec<(Fix128, Vec3Fix)> = Vec::new();
        let n_bodies = self.body_count();

        // 1. Predict positions (damping is applied once per frame in `step`,
        //    1.2.0 — per substep it made the terminal velocity depend on
        //    `substeps`, the same defect as the rigid-body solver's R2-1)
        let before = sum_of(&self.velocities);
        for i in 0..n {
            self.velocities[i] = self.velocities[i] + self.config.gravity * dt;
            self.predicted[i] = self.positions[i] + self.velocities[i] * dt;
        }
        let after_gravity = sum_of(&self.velocities);
        self.step_momentum.gravity = self.step_momentum.gravity + (after_gravity - before);

        // 3. Density constraint iterations (Jacobi: every lambda, then every correction)
        let s_ref = self.reference_gradient_sq;
        let artificial = self.config.artificial_pressure;
        let w_dq = poly6(h_sq * Fix128::from_ratio(1, 25), h);
        let mut corrections = vec![Vec3Fix::ZERO; n];
        let mut total_correction = Vec3Fix::ZERO;
        // sum_i x_i x (the fluid pairs' part of particle i's correction), with x_i the
        // position at the start of the substep (see `Fluid::pair_angular`)
        let mut pair_arm = Vec3Fix::ZERO;
        let mut wall_corrections = vec![Vec3Fix::ZERO; self.boundary.len()];
        let mut tank_correction = Vec3Fix::ZERO;
        let mut body_corrections = vec![Vec3Fix::ZERO; n_bodies];
        let mut particle_corrections = vec![Vec3Fix::ZERO; n * n_bodies];
        let mut body_samples = vec![(Fix128::ZERO, Vec3Fix::ZERO); n * n_bodies];
        let mut pair_start = vec![0usize; n + 1];
        let mut pairs: Vec<(usize, Fix128, Vec3Fix, Fix128)> = Vec::new();
        for _ in 0..self.config.iterations {
            // 2. Spatial grid on the predicted fluid positions and the boundary, rebuilt
            //    every iteration: the corrections move `predicted`, and a grid built on the
            //    positions of an earlier iteration finds a pair near a cell edge from one side
            //    only, so the pair's push is not equal and opposite (the fluid-side total and
            //    the solids' forces then differ; see MODEL "Newton 3")
            self.rebuild_grid();
            pairs.clear();
            for i in 0..n {
                pair_start[i] = pairs.len();
                let at = self.home(self.predicted[i]);
                self.grid.query_neighbors_into(at, &mut neighbors_buf);
                let mut density = Fix128::ZERO;
                let mut sum_grad_sq = Fix128::ZERO;
                let mut grad_i = Vec3Fix::ZERO;

                for &j in &neighbors_buf {
                    let delta = at - self.predicted_point(j);
                    let r_sq = delta.length_squared();
                    if r_sq >= h_sq {
                        continue; // poly6 is exactly 0 here and the gradient is skipped
                    }

                    density = density + self.config.particle_mass * poly6(r_sq, h);

                    if !r_sq.is_zero() {
                        let r = r_sq.sqrt();
                        let dir = delta / r;
                        let sg = spiky_grad(r, h);
                        let grad = dir * (sg * vol);
                        grad_i = grad_i + grad;
                        sum_grad_sq = sum_grad_sq + grad.length_squared();
                        pairs.push((j, r_sq, dir, sg));
                    }
                }

                if n_bodies > 0 {
                    body_buf.clear();
                    self.sample_bodies(self.predicted[i], &mut body_buf);
                    for (k, &(r_b, g_b)) in body_buf.iter().enumerate() {
                        density = density + r_b;
                        grad_i = grad_i + g_b * self.inv_rest_density;
                        body_samples[i * n_bodies + k] = (r_b, g_b);
                    }
                }

                self.densities[i] = density;
                sum_grad_sq = sum_grad_sq + grad_i.length_squared();

                // `C >= 0` (a liquid carries no tension beyond its cohesion)
                let mut constraint = density * self.inv_rest_density - Fix128::ONE;
                if constraint < Fix128::ZERO {
                    constraint = Fix128::ZERO;
                }
                let denom = sum_grad_sq + self.config.epsilon * s_ref;
                self.lambdas[i] = if sum_grad_sq.is_zero() || denom.is_zero() {
                    Fix128::ZERO
                } else {
                    -constraint / denom
                };
            }

            pair_start[n] = pairs.len();
            for (i, slot) in corrections.iter_mut().enumerate() {
                let mut correction = Vec3Fix::ZERO;
                let mut fluid_pairs = Vec3Fix::ZERO;
                for &(j, r_sq, dir, sg) in &pairs[pair_start[i]..pair_start[i + 1]] {
                    let grad = dir * sg;
                    let mut lambda_sum = self.lambdas[i];
                    let j = self.entry_base(j);
                    if j < n {
                        lambda_sum = lambda_sum + self.lambdas[j];
                    } else {
                        wall_corrections[j - n] = wall_corrections[j - n]
                            + grad * self.lambdas[i] * vol * self.config.relaxation;
                    }
                    if !artificial.is_zero() && !w_dq.is_zero() && !s_ref.is_zero() {
                        let ratio = poly6(r_sq, h) / w_dq;
                        let r2 = ratio * ratio;
                        lambda_sum = lambda_sum - artificial * r2 * r2 / s_ref;
                    }
                    let term = grad * lambda_sum;
                    correction = correction + term;
                    if j < n {
                        fluid_pairs = fluid_pairs + term;
                    }
                }
                let mut correction = correction * vol * self.config.relaxation;
                pair_arm =
                    pair_arm + self.positions[i].cross(fluid_pairs * vol * self.config.relaxation);
                if n_bodies > 0 {
                    let scale = self.lambdas[i] * self.inv_rest_density * self.config.relaxation;
                    let samples = &body_samples[i * n_bodies..(i + 1) * n_bodies];
                    let mut total = Vec3Fix::ZERO;
                    let mut near = [usize::MAX; 2];
                    let mut near_count = 0usize;
                    for (k, &(r_b, g_b)) in samples.iter().enumerate() {
                        total = total + g_b * scale;
                        if !r_b.is_zero() {
                            if near_count < 2 {
                                near[near_count] = k;
                            }
                            near_count += 1;
                        }
                    }
                    correction = correction + total;
                    // share the solids' push (see the fluid_boundary_map MODEL); the last
                    // share is the total minus the others, so the shares sum to it exactly
                    let mut split = None;
                    if near_count == 2 {
                        let (a, b) = (near[0], near[1]);
                        let (r_a, _) = samples[a];
                        let (r_b, _) = samples[b];
                        let share_b = r_b / (r_a + r_b);
                        // each normal is a read of its solid's field, checked like a
                        // contact: a solid refused (now or earlier in the step) gives no
                        // normal, and the pair is not split
                        let n_a = self.checked_body_normal(a, self.predicted[i]);
                        let n_b = self.checked_body_normal(b, self.predicted[i]);
                        if let (Some(n_a), Some(n_b)) = (n_a, n_b) {
                            if let Some(to_b) = Self::split_pair(total, n_a, n_b, share_b) {
                                split = Some((a, b, to_b));
                            }
                        }
                    }
                    if let Some((a, b, to_b)) = split {
                        body_corrections[b] = body_corrections[b] + to_b;
                        body_corrections[a] = body_corrections[a] + (total - to_b);
                        particle_corrections[i * n_bodies + b] =
                            particle_corrections[i * n_bodies + b] + to_b;
                        particle_corrections[i * n_bodies + a] =
                            particle_corrections[i * n_bodies + a] + (total - to_b);
                    } else {
                        let mut credited = Vec3Fix::ZERO;
                        let last = samples.len() - 1;
                        for (k, &(_, g_b)) in samples.iter().enumerate() {
                            let own = if k == last {
                                total - credited
                            } else {
                                g_b * scale
                            };
                            credited = credited + own;
                            body_corrections[k] = body_corrections[k] + own;
                            particle_corrections[i * n_bodies + k] =
                                particle_corrections[i * n_bodies + k] + own;
                        }
                    }
                }
                *slot = correction;
            }
            for (p, c) in self.predicted.iter_mut().zip(&corrections) {
                *p = *p + *c;
                total_correction = total_correction + *c;
            }
            // the tank wall: a predicted position outside is moved back onto the box, a hard
            // constraint like a solid's surface in Macklin & Mueller 2013 (Algorithm 1, the
            // collision response inside the solver loop); the move is the wall's push and
            // counts with the other corrections
            if let Some(tank) = self.tank {
                for p in &mut self.predicted {
                    let back = tank.push_back(*p);
                    *p = *p + back;
                    total_correction = total_correction + back;
                    tank_correction = tank_correction + back;
                }
            }
        }
        let force_per_correction = if dt.is_zero() {
            Fix128::ZERO
        } else {
            self.config.particle_mass / (dt * dt)
        };
        self.boundary_force = total_correction * force_per_correction;
        self.boundary_forces = wall_corrections
            .into_iter()
            .map(|c| c * force_per_correction)
            .collect();
        // the tank's push is a wall force like the boundary particles' (it has no particle
        // of its own, so it goes to the wall impulse directly)
        if self.tank.is_some() {
            self.wall_impulse = self.wall_impulse + tank_correction * force_per_correction * dt;
        }
        // the solids receive the reaction of the corrections they gave the fluid
        self.body_particle_forces = particle_corrections
            .into_iter()
            .map(|c| -(c * force_per_correction))
            .collect();
        self.body_forces = body_corrections
            .into_iter()
            .map(|c| -(c * force_per_correction))
            .collect();

        // the density corrections' torque on the solids, with the particles still at the
        // start of the substep, and the fluid pairs' own angular change
        self.accumulate_density_torques(dt);
        if !dt.is_zero() {
            self.pair_angular = self.pair_angular + pair_arm * (self.config.particle_mass / dt);
        }

        // 4. Update velocities and positions
        let inv_dt = Fix128::ONE / dt;
        for i in 0..n {
            self.velocities[i] = (self.predicted[i] - self.positions[i]) * inv_dt;
            self.positions[i] = self.predicted[i];
        }
        let mut mark = sum_of(&self.velocities);
        self.step_momentum.constraints = self.step_momentum.constraints + (mark - after_gravity);

        // 4b. Contact with the density-map solids: a centre inside a solid is put back on its
        //     surface and loses its normal velocity relative to the solid; the fluid's
        //     momentum change is the solid's reaction (Newton 3, credited per solid and per
        //     particle)
        #[cfg(feature = "std")]
        let carried;
        #[cfg(feature = "std")]
        {
            self.resolve_body_contacts(inv_dt);
            carried = self.carried_by_resisting_solids();
            // 4c. Friction, bounded by the whole push of the density map and the contact. Its
            //     shift may leave a hollow surface: the contact puts such a centre back
            if self.apply_body_friction(dt, inv_dt) {
                self.resolve_body_contacts(inv_dt);
            }
        }
        // a solid's contact may push a centre through the tank wall: the tank holds it
        // again, so no stage leaves a particle outside
        self.hold_in_tank();
        mark = self.add_stage(mark, |m| &mut m.contacts);
        #[cfg(feature = "std")]
        let mut pieces = (!carried.is_empty()).then(|| Pieces::apart(n));
        #[cfg(not(feature = "std"))]
        let mut pieces = None;

        // the contact, the friction and the tank moved particles since the last build: the
        // stages below read a grid of the places they left (see MODEL, "the stages after the
        // constraint"). A stage at coefficient 0 changes nothing, whatever pairs it finds
        let read = !self.config.viscosity.is_zero()
            || !self.config.surface_tension.is_zero()
            || !self.config.vorticity_strength.is_zero();
        if read || pieces.is_some() || self.config.iterations == 0 {
            self.rebuild_grid();
        }
        // 5. Apply viscosity (XSPH); the pairs it meets are the connected ones
        self.apply_viscosity(pieces.as_mut());
        mark = self.add_stage(mark, |m| &mut m.viscosity);

        // 5b. Ground resistance: the solids slow each connected piece as a whole. Its forces
        //     belong to the solids' forces of this substep, so the impulses are summed after it
        #[cfg(feature = "std")]
        if let Some(pieces) = pieces {
            self.apply_ground_resistance(dt, inv_dt, &carried, pieces);
            mark = self.add_stage(mark, |m| &mut m.contacts);
        }
        self.accumulate_impulses(dt);

        // 6. Surface tension (cohesion acceleration toward neighbors)
        if !self.config.surface_tension.is_zero() {
            self.apply_surface_tension(dt);
        }
        mark = self.add_stage(mark, |m| &mut m.cohesion);

        // 7. Vorticity confinement (re-inject rotational energy lost to damping)
        if !self.config.vorticity_strength.is_zero() {
            self.apply_vorticity_confinement(dt);
        }
        self.add_stage(mark, |m| &mut m.vorticity);

        // 8. Periodic axes: back into `[lo, hi)` (last, so the grid and its images above
        //    stay consistent with the positions they were built on)
        self.wrap_periodic();
    }

    /// Positions (and predicted positions) brought into `[lo, hi)` on each periodic axis
    fn wrap_periodic(&mut self) {
        for (axis, range) in self.config.periodic.iter().enumerate() {
            let Some(range) = *range else { continue };
            let (lo, hi) = (range.lo, range.hi);
            let l = hi - lo;
            for (p, q) in self.positions.iter_mut().zip(self.predicted.iter_mut()) {
                let mut c = axis_of(*p, axis);
                while c < lo {
                    c = c + l;
                }
                while c >= hi {
                    c = c - l;
                }
                set_axis(p, axis, c);
                set_axis(q, axis, c);
            }
        }
    }

    /// `p` brought into the range of every periodic axis by whole periods: from there every
    /// neighbour has a copy in the grid
    #[inline]
    fn home(&self, mut p: Vec3Fix) -> Vec3Fix {
        for (axis, range) in self.config.periodic.iter().enumerate() {
            let Some(range) = *range else { continue };
            let l = range.hi - range.lo;
            let mut c = axis_of(p, axis);
            while c < range.lo {
                c = c + l;
            }
            while c >= range.hi {
                c = c - l;
            }
            set_axis(&mut p, axis, c);
        }
        p
    }

    /// The fluid or boundary entry a grid entry stands for (itself unless it is an image)
    #[inline]
    fn entry_base(&self, j: usize) -> usize {
        let base_count = self.predicted.len() + self.boundary.len();
        if j < base_count {
            j
        } else {
            self.images[j - base_count].0
        }
    }

    /// The shift of a grid entry (zero unless it is a periodic image)
    #[inline]
    fn entry_shift(&self, j: usize) -> Vec3Fix {
        let base_count = self.predicted.len() + self.boundary.len();
        if j < base_count {
            Vec3Fix::ZERO
        } else {
            self.images[j - base_count].1
        }
    }

    /// Current position of a fluid grid entry (`entry_base(j) < n`), image shift included
    #[inline]
    fn fluid_point(&self, j: usize) -> Vec3Fix {
        self.positions[self.entry_base(j)] + self.entry_shift(j)
    }

    /// Predicted position of grid entry `j` (boundary particles do not move)
    #[inline]
    fn predicted_point(&self, j: usize) -> Vec3Fix {
        let n = self.predicted.len();
        let base_count = n + self.boundary.len();
        if j < n {
            self.predicted[j]
        } else if j < base_count {
            self.boundary[j - n]
        } else {
            let (e, shift) = self.images[j - base_count];
            self.predicted_point(e) + shift
        }
    }

    /// `exp(-(damping_rate * dt))` once per `step(dt)` call; a rate of 0 writes nothing
    /// (no rounding of an undamped velocity, and the stage sum stays zero).
    fn apply_frame_damping(&mut self, dt: Fix128) {
        if self.config.damping_rate == DampingRate::NONE {
            return;
        }
        let before = sum_of(&self.velocities);
        let d = self.config.damping_rate.kept_over(dt);
        for v in &mut self.velocities {
            *v = *v * d;
        }
        self.add_stage(before, |m| &mut m.damping);
    }

    /// Add `sum_i v_i - mark` to the stage `field` picks; returns the new sum
    fn add_stage(
        &mut self,
        mark: Vec3Fix,
        field: fn(&mut StepMomentum) -> &mut Vec3Fix,
    ) -> Vec3Fix {
        let now = sum_of(&self.velocities);
        let slot = field(&mut self.step_momentum);
        *slot = *slot + (now - mark);
        now
    }

    /// Particle volume `m / ρ₀` — the SPH normalisation that turns a kernel
    /// sum `Σ_j W_ij` into a dimensionless number of order 1 (and `Σ_j ∇W_ij`
    /// into `O(1/h)`), so the cohesion and confinement terms below are
    /// accelerations with the documented coefficients, not raw kernel sums.
    #[inline]
    fn particle_volume(&self) -> Fix128 {
        self.config.particle_mass * self.inv_rest_density
    }

    /// XSPH viscosity: `v_i += c * sum_j (m/rho_0) W_ij (v_j - v_i)` over fluid
    /// neighbours (paper eq. 17 with the SPH volume, so `c` is unit-free)
    ///
    /// `pieces`, where given, gets every pair nearer than the kernel radius joined.
    fn apply_viscosity(&mut self, mut pieces: Option<&mut Pieces>) {
        let n = self.particle_count();
        let h = self.config.kernel_radius;
        let h_sq = h * h;
        let c = self.config.viscosity * self.particle_volume();

        let velocities_copy: Vec<Vec3Fix> = self.velocities.clone();
        let mut neighbors_buf = Vec::new();

        for i in 0..n {
            let at = self.home(self.positions[i]);
            self.grid.query_neighbors_into(at, &mut neighbors_buf);
            let mut sum = Vec3Fix::ZERO;

            for &j in &neighbors_buf {
                let b = self.entry_base(j);
                if b >= n {
                    continue;
                }
                let delta = at - self.fluid_point(j);
                let r_sq = delta.length_squared();
                if let Some(pieces) = pieces.as_deref_mut() {
                    // seen from both sides: the higher number joins
                    if b < i && r_sq < h_sq {
                        pieces.join(i, b);
                    }
                }
                let w = poly6(r_sq, h);
                sum = sum + (velocities_copy[b] - velocities_copy[i]) * w;
            }

            self.velocities[i] = self.velocities[i] + sum * c;
        }
    }

    /// Surface tension via pairwise cohesion accelerations
    /// (Becker & Teschner 2007 form):
    /// `Δv_i = κ · dt · Σ_j (m_j / ρ₀) · (x_j − x_i)/r · W(r)`.
    ///
    /// Pairwise antisymmetric, so the centre of mass is untouched. Before
    /// 1.2.0 the un-normalised kernel sum (`W ≈ 260` at `r = h/2`,
    /// `h = 0.2`) was added straight to the velocity without `m/ρ₀` or `dt`,
    /// which threw a resting 5×5×5 block apart by ±4 m in a single frame at
    /// the default coefficient (`tests/default_configs.rs`).
    fn apply_surface_tension(&mut self, dt: Fix128) {
        let n = self.particle_count();
        let h = self.config.kernel_radius;
        let h_sq = h * h;
        let coeff = self.config.surface_tension * dt * self.particle_volume();
        let mut neighbors_buf = Vec::new();

        for i in 0..n {
            let at = self.home(self.positions[i]);
            self.grid.query_neighbors_into(at, &mut neighbors_buf);
            let mut force = Vec3Fix::ZERO;

            for &j in &neighbors_buf {
                if self.entry_base(j) >= n {
                    continue;
                }
                let delta = self.fluid_point(j) - at;
                let r_sq = delta.length_squared();
                if r_sq.is_zero() || r_sq >= h_sq {
                    continue;
                }
                let r = r_sq.sqrt();
                let w = poly6(r_sq, h);
                force = force + delta / r * w;
            }

            self.velocities[i] = self.velocities[i] + force * coeff;
        }
    }

    /// Vorticity confinement (Macklin & Müller 2013, §5):
    /// `ω_i = Σ_j (m_j/ρ₀) (v_j − v_i) × ∇W_ij`,
    /// `η_i = Σ_j (m_j/ρ₀) |ω_j| ∇W_ij`, `N = η/|η|`,
    /// `Δv_i = ε · dt · (N × ω_i)`.
    ///
    /// Same 1.2.0 normalisation fix as `apply_surface_tension`: the kernel
    /// sums carry `m/ρ₀` and the confinement acceleration is integrated over
    /// `dt` instead of being added to the velocity as-is.
    fn apply_vorticity_confinement(&mut self, dt: Fix128) {
        let n = self.particle_count();
        let h = self.config.kernel_radius;
        let h_sq = h * h;
        let vol = self.particle_volume();
        let epsilon = self.config.vorticity_strength * dt;
        let mut neighbors_buf = Vec::new();

        // Compute per-particle curl of velocity
        let mut curls: Vec<Vec3Fix> = vec![Vec3Fix::ZERO; n];
        for (i, curl_out) in curls.iter_mut().enumerate() {
            let at = self.home(self.positions[i]);
            self.grid.query_neighbors_into(at, &mut neighbors_buf);
            let mut curl = Vec3Fix::ZERO;
            for &j in &neighbors_buf {
                let b = self.entry_base(j);
                if b >= n {
                    continue;
                }
                let delta = self.fluid_point(j) - at;
                let r_sq = delta.length_squared();
                if r_sq.is_zero() || r_sq >= h_sq {
                    continue;
                }
                let r = r_sq.sqrt();
                let grad_mag = spiky_grad(r, h) * vol;
                let grad = delta / r * grad_mag;
                let vel_diff = self.velocities[b] - self.velocities[i];
                curl = curl + vel_diff.cross(grad);
            }
            *curl_out = curl;
        }

        // Apply confinement force: f = epsilon * (N x omega)
        // where N = normalize(gradient of |omega|)
        for i in 0..n {
            let at = self.home(self.positions[i]);
            self.grid.query_neighbors_into(at, &mut neighbors_buf);
            let mut grad_mag_curl = Vec3Fix::ZERO;
            for &j in &neighbors_buf {
                let b = self.entry_base(j);
                if b >= n {
                    continue;
                }
                let delta = self.fluid_point(j) - at;
                let r_sq = delta.length_squared();
                if r_sq.is_zero() || r_sq >= h_sq {
                    continue;
                }
                let r = r_sq.sqrt();
                let grad_w = spiky_grad(r, h) * vol;
                // PBF eq. 16 uses |ω_j| at the neighbour
                grad_mag_curl = grad_mag_curl + delta / r * (grad_w * curls[b].length());
            }
            if grad_mag_curl.length_squared().is_zero() {
                continue;
            }
            let n_vec = grad_mag_curl.normalize();
            let force = n_vec.cross(curls[i]) * epsilon;
            self.velocities[i] = self.velocities[i] + force;
        }
    }

    /// Put every centre outside the tank back on it (the closest point, [`Tank`]) and remove
    /// the velocity component that points out through the face it crossed (inelastic, as
    /// a solid's contact); the momentum change is the wall's, added to the wall impulse.
    /// Nothing runs without a tank.
    fn hold_in_tank(&mut self) {
        let Some(tank) = self.tank else {
            return;
        };
        let m = self.config.particle_mass;
        for i in 0..self.particle_count() {
            let back = tank.push_back(self.positions[i]);
            if back == Vec3Fix::ZERO {
                continue;
            }
            let v = self.velocities[i];
            // an axis pushed inward (`back` > 0 means the centre was below the lower face)
            // keeps only a velocity pointing inward
            let keep = |b: Fix128, c: Fix128| {
                if (b > Fix128::ZERO && c < Fix128::ZERO) || (b < Fix128::ZERO && c > Fix128::ZERO)
                {
                    Fix128::ZERO
                } else {
                    c
                }
            };
            let held = Vec3Fix::new(keep(back.x, v.x), keep(back.y, v.y), keep(back.z, v.z));
            self.wall_impulse = self.wall_impulse + (held - v) * m;
            self.positions[i] = self.positions[i] + back;
            self.predicted[i] = self.positions[i];
            self.velocities[i] = held;
        }
    }

    /// The number of centres outside the tank now (0 without a tank). A step keeps every
    /// centre inside by construction ([`Fluid::with_tank`]), so this reads 0 after a step;
    /// a positive count means a position was written outside since (the `pub` positions)
    /// or a stage bypassed the tank. [`Fluid::step`] does not report it: read it after a
    /// step until the step's refusal carries it.
    #[must_use]
    pub fn escaped(&self) -> usize {
        self.tank.map_or(0, |tank| {
            self.positions.iter().filter(|p| tank.outside(**p)).count()
        })
    }

    /// Resolve SDF boundary collisions
    #[cfg(feature = "std")]
    fn resolve_sdf_boundary(
        &mut self,
        sdf_colliders: &[SdfCollider],
        reads: &mut crate::sdf_collider::StepReads,
    ) {
        for i in 0..self.particle_count() {
            for (k, sdf) in sdf_colliders.iter().enumerate() {
                // For containment: push particles inside if they escape
                if let Some((p, v)) = sdf_contact(
                    sdf,
                    self.positions[i],
                    self.velocities[i],
                    ContactSide::Container,
                    || reads.readable(sdf, k, 0.0),
                ) {
                    self.positions[i] = p;
                    self.predicted[i] = p;
                    self.velocities[i] = v;
                }
            }
        }
    }

    /// Contact with the solids added by [`Fluid::with_sdf_body`]: a centre inside a solid
    /// (`SDF < 0`) goes back to its surface along the solid's normal and its normal velocity
    /// is removed (inelastic); `m dv / dt` of each contact is added to the
    /// force on the fluid and taken from that solid's force
    #[cfg(feature = "std")]
    fn resolve_body_contacts(&mut self, inv_dt: Fix128) {
        let m = self.config.particle_mass;
        let n_bodies = self.bodies.len();
        // a centre inside two solids at once (a concave corner, or where two solids meet)
        // leaves one projection on its other side; passes repeat until no centre is inside,
        // at most CONTACT_PASSES times (a fixed count, so the result is deterministic)
        for _ in 0..CONTACT_PASSES {
            let mut moved = false;
            for k in 0..n_bodies {
                let mut on_fluid = Vec3Fix::ZERO;
                for i in 0..self.particle_count() {
                    if let Some((p, v)) = self.checked_body_contact(k, i) {
                        let dv = v - self.velocities[i];
                        let push = dv * (m * inv_dt);
                        on_fluid = on_fluid + push;
                        if let Some(f) = self.body_particle_forces.get_mut(i * n_bodies + k) {
                            *f = *f - push;
                        }
                        // the push's angular impulse on the solid, at the particle where
                        // the contact found it, and the projection's jump (see
                        // `Fluid::contact_jump`)
                        let origin = self.body_origin(k);
                        if let Some(l) = self.body_angular_impulses.get_mut(k) {
                            *l = *l - (self.positions[i] - origin).cross(dv * m);
                        }
                        self.contact_jump =
                            self.contact_jump + (p - self.positions[i]).cross(v) * m;
                        self.positions[i] = p;
                        self.predicted[i] = p;
                        self.velocities[i] = v;
                        moved = true;
                    }
                }
                if !on_fluid.length_squared().is_zero() {
                    self.boundary_force = self.boundary_force + on_fluid;
                    if let Some(f) = self.body_forces.get_mut(k) {
                        *f = *f - on_fluid;
                    }
                }
            }
            if !moved {
                break;
            }
        }
        // what the passes left: 0 unless the cap ran out (read by `contact_left_inside`)
        let mut left = 0;
        for i in 0..self.particle_count() {
            let inside = (0..n_bodies).any(|k| self.checked_body_contact(k, i).is_some());
            if inside {
                left += 1;
            }
        }
        self.contact_left_inside = left;
    }

    /// Coulomb friction at the solids (module MODEL, "friction at the solids"): each particle
    /// a solid pushed in this substep loses up to `mu N` of its speed along that solid's
    /// surface, and its position moves by the same change times `dt`. Solids in index order.
    /// Returns whether any particle was changed.
    #[cfg(feature = "std")]
    fn apply_body_friction(&mut self, dt: Fix128, inv_dt: Fix128) -> bool {
        let m = self.config.particle_mass;
        if m.is_zero() {
            return false;
        }
        let n_bodies = self.bodies.len();
        let speed_per_force = dt / m;
        let mut moved = false;
        for k in 0..n_bodies {
            let mu = self.bodies[k].friction().value();
            if mu.is_zero() {
                continue;
            }
            let origin = self.body_origin(k);
            let mut on_fluid = Vec3Fix::ZERO;
            for i in 0..self.particle_count() {
                let slot = i * n_bodies + k;
                let Some(&on_solid) = self.body_particle_forces.get(slot) else {
                    break;
                };
                if on_solid == Vec3Fix::ZERO {
                    continue;
                }
                let x = self.positions[i];
                // a solid refused at a read has no normal for the rest of the step
                let Some(n) = self.checked_body_normal(k, x) else {
                    break;
                };
                let push = -(on_solid.dot(n) * speed_per_force);
                if push <= Fix128::ZERO {
                    continue;
                }
                self.body_frictions[k].push = self.body_frictions[k].push + push * m;
                let slip = self.velocities[i] - self.bodies[k].surface_velocity(x);
                let along = slip - n * slip.dot(n);
                let speed = along.length();
                if speed.is_zero() {
                    continue;
                }
                let bound = mu * push;
                let dv = if bound >= speed {
                    -along
                } else {
                    -(along * (bound / speed))
                };
                let shift = dv * dt;
                let v = self.velocities[i] + dv;
                let given = dv * m;
                let force = given * inv_dt;
                on_fluid = on_fluid + force;
                self.body_particle_forces[slot] = on_solid - force;
                self.body_frictions[k].impulse = self.body_frictions[k].impulse - given;
                if let Some(l) = self.body_angular_impulses.get_mut(k) {
                    *l = *l - (x - origin).cross(given);
                }
                self.contact_jump = self.contact_jump + shift.cross(v) * m;
                self.positions[i] = x + shift;
                self.predicted[i] = self.positions[i];
                self.velocities[i] = v;
                moved = true;
            }
            self.boundary_force = self.boundary_force + on_fluid;
            if let Some(f) = self.body_forces.get_mut(k) {
                *f = *f - on_fluid;
            }
        }
        moved
    }

    /// The solids with a ground resistance that pushed on the fluid in this substep, each with
    /// the force every particle put on it (map and contact; called before the friction, so
    /// without it)
    #[cfg(feature = "std")]
    fn carried_by_resisting_solids(&self) -> Vec<(usize, Vec<Vec3Fix>)> {
        let n_bodies = self.bodies.len();
        let mut carried = Vec::new();
        for (k, body) in self.bodies.iter().enumerate() {
            if body.resistance() == GroundResistance::NONE {
                continue;
            }
            let forces: Vec<Vec3Fix> = self
                .body_particle_forces
                .iter()
                .skip(k)
                .step_by(n_bodies)
                .copied()
                .collect();
            if forces.iter().any(|f| *f != Vec3Fix::ZERO) {
                carried.push((k, forces));
            }
        }
        carried
    }

    /// Ground resistance (module MODEL): every connected piece loses the share
    /// `min(1, rate dt load)` of its mean velocity along each solid that carries it, all its
    /// particles the same. Places do not move. Solids in index order.
    #[cfg(feature = "std")]
    fn apply_ground_resistance(
        &mut self,
        dt: Fix128,
        inv_dt: Fix128,
        carried: &[(usize, Vec<Vec3Fix>)],
        pieces: Pieces,
    ) {
        struct Piece {
            size: usize,
            velocity: Vec3Fix,
            place: Vec3Fix,
        }
        let (piece_of, count) = pieces.numbered();
        self.pieces = Some(self.pieces.map_or(count, |most| most.max(count)));
        let m = self.config.particle_mass;
        let g = self.config.gravity.checked_length_scaled();
        let n_bodies = self.bodies.len();
        let mut sums: Vec<Piece> = (0..count)
            .map(|_| Piece {
                size: 0,
                velocity: Vec3Fix::ZERO,
                place: Vec3Fix::ZERO,
            })
            .collect();
        for ((&piece, v), x) in piece_of.iter().zip(&self.velocities).zip(&self.positions) {
            let sum = &mut sums[piece];
            sum.size += 1;
            sum.velocity = sum.velocity + *v;
            sum.place = sum.place + *x;
        }
        // the first of the largest pieces
        let largest = (0..count).rev().max_by_key(|&piece| sums[piece].size);
        for (k, forces) in carried {
            let k = *k;
            let resistance = self.bodies[k].resistance();
            let origin = self.body_origin(k);
            let mut pushes = vec![Vec3Fix::ZERO; count];
            for (&piece, on_solid) in piece_of.iter().zip(forces) {
                pushes[piece] = pushes[piece] - *on_solid;
            }
            let mut changes = vec![Vec3Fix::ZERO; count];
            let mut on_fluid = Vec3Fix::ZERO;
            for (piece, sum) in sums.iter_mut().enumerate() {
                let size = Fix128::from_int(sum.size as i64);
                let weight = g.and_then(|g| (m * size).checked_mul(g));
                let Some((normal, load)) = carried_share(pushes[piece], weight) else {
                    continue;
                };
                if Some(piece) == largest {
                    self.ground_drags[k].loaded_time = self.ground_drags[k].loaded_time + load * dt;
                }
                let middle = over(sum.place, size);
                let slip = over(sum.velocity, size) - self.bodies[k].surface_velocity(middle);
                let along = slip - normal * slip.dot(normal);
                let change = -(along * resistance.share(dt, load));
                let summed = change * size;
                sum.velocity = sum.velocity + summed;
                changes[piece] = change;
                let given = summed * m;
                on_fluid = on_fluid + given * inv_dt;
                self.ground_drags[k].impulse = self.ground_drags[k].impulse - given;
                self.body_angular_impulses[k] =
                    self.body_angular_impulses[k] - (middle - origin).cross(given);
            }
            for (i, &piece) in piece_of.iter().enumerate() {
                let change = changes[piece];
                if change != Vec3Fix::ZERO {
                    self.velocities[i] = self.velocities[i] + change;
                    let slot = i * n_bodies + k;
                    self.body_particle_forces[slot] =
                        self.body_particle_forces[slot] - change * m * inv_dt;
                }
            }
            self.boundary_force = self.boundary_force + on_fluid;
            self.body_forces[k] = self.body_forces[k] - on_fluid;
        }
    }

    /// [`body_contact`] of solid `k` and particle `i` through the solid's token:
    /// `None` for a solid refused earlier in the step, and for one refused at
    /// this read (the refusal is kept, the first only, and the token dropped,
    /// so the solid takes no further contact this step)
    #[cfg(feature = "std")]
    fn checked_body_contact(&mut self, k: usize, i: usize) -> Option<(Vec3Fix, Vec3Fix)> {
        let (p, v) = (self.positions[i], self.velocities[i]);
        let body = self.bodies.get(k)?;
        let token = self.body_tokens.get_mut(k)?;
        let refusal = &mut self.body_refusal;
        body_contact(body, p, v, || body_readable(body, k, token, refusal))
    }

    /// Whether solid `k` may be read now: its token (made at the start of the
    /// step) reads the field's walls and clearance again. `false` for a solid
    /// refused earlier in the step, and for one refused at this read (the
    /// refusal is kept, the first only, and the token dropped, so the solid is
    /// read no further this step)
    #[cfg(feature = "std")]
    fn checked_body_read(&mut self, k: usize) -> bool {
        match (self.bodies.get(k), self.body_tokens.get_mut(k)) {
            (Some(body), Some(token)) => body_readable(body, k, token, &mut self.body_refusal),
            _ => false,
        }
    }
}

/// `sum / count`, each component divided once. A division by one gives the same bits back, so a
/// piece of one particle, of which a spray has many, is spared it
#[cfg(feature = "std")]
fn over(sum: Vec3Fix, count: Fix128) -> Vec3Fix {
    if count == Fix128::ONE {
        return sum;
    }
    Vec3Fix::new(sum.x / count, sum.y / count, sum.z / count)
}

/// The direction of `push` and the share of `weight` it carries, at most 1. `None` without a
/// push or a weight; a weight beyond the number range (`None`) is one no push carries.
/// The largest component is divided out first, so neither a small push loses its direction nor
/// a large one its length in the squares.
#[cfg(feature = "std")]
fn carried_share(push: Vec3Fix, weight: Option<Fix128>) -> Option<(Vec3Fix, Fix128)> {
    let weight = weight?;
    let most = push.x.abs().max(push.y.abs()).max(push.z.abs());
    if most.is_zero() || weight <= Fix128::ZERO {
        return None;
    }
    let shape = over(push, most);
    let length = shape.length();
    let load = if most >= weight {
        Fix128::ONE
    } else {
        (most / weight * length).min(Fix128::ONE)
    };
    Some((over(shape, length), load))
}

/// Component `axis` (0 x, 1 y, 2 z) of `p`
#[inline]
fn axis_of(p: Vec3Fix, axis: usize) -> Fix128 {
    match axis {
        0 => p.x,
        1 => p.y,
        _ => p.z,
    }
}

/// Set component `axis` (0 x, 1 y, 2 z) of `p`
#[inline]
fn set_axis(p: &mut Vec3Fix, axis: usize, c: Fix128) {
    match axis {
        0 => p.x = c,
        1 => p.y = c,
        _ => p.z = c,
    }
}

/// Contact passes over the density-map solids per substep (see `resolve_body_contacts`)
#[cfg(feature = "std")]
const CONTACT_PASSES: usize = 4;

/// [`Fluid::checked_body_read`] on the parts it needs: the token of solid `k`
/// reads the field's walls and clearance again; a refusal drops the token and
/// is kept in `first` (the first only)
#[cfg(feature = "std")]
fn body_readable(
    body: &crate::fluid_boundary_map::FluidBody,
    k: usize,
    token: &mut Option<crate::sdf_collider::CheckedReach>,
    first: &mut Option<FluidBodyRefusal>,
) -> bool {
    let Some(checked) = *token else {
        return false;
    };
    match checked.read_collider(body.sdf(), 0.0) {
        Ok(()) => true,
        Err(refusal) => {
            *token = None;
            first.get_or_insert(FluidBodyRefusal { body: k, refusal });
            false
        }
    }
}

/// Contact of a fluid centre with a solid (see `sdf_contact`): a static solid uses its SDF
/// in world space; a solid in a body frame reads its SDF at the body-frame point, moves the
/// centre along the world normal and removes the normal velocity relative to the solid's
/// material point (`v - ((v - v_b) . n) n`, with `v_b = v_body + w x (p - x_body)`)
#[cfg(feature = "std")]
fn body_contact(
    body: &crate::fluid_boundary_map::FluidBody,
    p: Vec3Fix,
    v: Vec3Fix,
    mut readable: impl FnMut() -> bool,
) -> Option<(Vec3Fix, Vec3Fix)> {
    let Some(frame) = body.frame() else {
        return sdf_contact(body.sdf(), p, v, ContactSide::Solid, readable);
    };
    let sdf = body.sdf();
    let (lx, ly, lz) = sdf.world_to_local(frame.to_body(p));
    if !readable() {
        return None;
    }
    let dist = sdf.field.distance(lx, ly, lz) * sdf.scale_f32;
    if dist >= 0.0 {
        return None;
    }
    if !readable() {
        return None;
    }
    let (nx, ny, nz) = sdf.field.normal(lx, ly, lz);
    let normal = frame.to_world(sdf.local_normal_to_world(nx, ny, nz));
    let p_new = p + normal * Fix128::from_f32(-dist);
    let relative = v - frame.point_velocity(p);
    Some((p_new, v - normal * relative.dot(normal)))
}

/// `sum_i v_i`, exact in fixed point (sums of `Fix128` do not round)
fn sum_of(v: &[Vec3Fix]) -> Vec3Fix {
    v.iter().fold(Vec3Fix::ZERO, |a, b| a + *b)
}

/// Why [`Fluid::step`] refused a solid: its index (in the order the solids
/// were added) and the refusal of its field
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FluidBodyRefusal {
    /// Index of the solid
    pub body: usize,
    /// The refusal of its field (reach 0)
    pub refusal: crate::sdf_collider::WalledFieldRefusal,
}

impl core::fmt::Display for FluidBodyRefusal {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "fluid solid {}: {}", self.body, self.refusal)
    }
}

/// An open-top box tank, `[min, max]` with no face at `max.y`: [`Tank::push_back`] and
/// [`Tank::outside`] never read `max.y`, so the side walls have no upper end (a centre above
/// `max.y` is still held by the `x` and `z` faces), and `max.y` is not a rim that stops anything.
///
/// MODEL. The interior's signed distance is `d(p) = |max(q, 0)| + min(max_a q_a, 0)` with
/// the face excesses `q = (min.x - x, x - max.x, min.y - y, min.z - z, z - max.z)` paired
/// per axis (at most one of each pair is positive); `d > 0` outside. Outside, `∇d =
/// max(q, 0) / |max(q, 0)|` per axis, so `p - d ∇d` is `p` minus the positive excess on
/// each axis: the closest point of the box, computed without the square root (exact in
/// `Fix128`). Inside (`d <= 0`) nothing moves. The per-axis excess is the closest point
/// only because the region is an axis-aligned box; another shape needs its own `d ∇d`.
/// Applied after every stage that moves a centre (each density iteration, the solids'
/// contacts, the colliders of [`Fluid::step_with_sdf`]), so a step leaves no centre
/// outside. Validated by `tests/analytic_fluid_tank_containment.rs` and
/// `tests/fluid_tank_wall.rs`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Tank {
    min: Vec3Fix,
    max: Vec3Fix,
}

impl Tank {
    /// `None` unless every side of `[min, max]` is positive
    #[must_use]
    pub fn new(min: Vec3Fix, max: Vec3Fix) -> Option<Self> {
        if min.x < max.x && min.y < max.y && min.z < max.z {
            Some(Self { min, max })
        } else {
            None
        }
    }

    /// The lower corner
    #[must_use]
    pub fn lower(&self) -> Vec3Fix {
        self.min
    }

    /// The upper corner (its `y` is never read by the wall: the top is open and the side
    /// walls have no upper end)
    #[must_use]
    pub fn upper(&self) -> Vec3Fix {
        self.max
    }

    /// `-d(p) ∇d(p)` for a point outside, `0` inside: the move that puts `p` on the
    /// closest point of the box
    #[must_use]
    pub fn push_back(&self, p: Vec3Fix) -> Vec3Fix {
        let axis = |v: Fix128, lo: Fix128, hi: Option<Fix128>| {
            if v < lo {
                lo - v
            } else if let Some(hi) = hi.filter(|&hi| v > hi) {
                hi - v
            } else {
                Fix128::ZERO
            }
        };
        Vec3Fix::new(
            axis(p.x, self.min.x, Some(self.max.x)),
            axis(p.y, self.min.y, None),
            axis(p.z, self.min.z, Some(self.max.z)),
        )
    }

    /// Whether `p` is outside the box (`d(p) > 0`)
    #[must_use]
    pub fn outside(&self, p: Vec3Fix) -> bool {
        p.x < self.min.x
            || p.x > self.max.x
            || p.y < self.min.y
            || p.z < self.min.z
            || p.z > self.max.z
    }
}

/// Why [`Fluid::step`] refused or stopped reading a solid
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum FluidStepRefusal {
    /// `dt <= 0` (the value given), refused before anything is written
    NonPositiveDt(Fix128),
    /// One of the fluid's own solids: at the start, with nothing written, or at a
    /// read during the step, which then finished without that solid's reads
    Body(FluidBodyRefusal),
}

impl core::fmt::Display for FluidStepRefusal {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::NonPositiveDt(dt) => write!(f, "fluid step: dt {dt:?} is not positive"),
            Self::Body(b) => b.fmt(f),
        }
    }
}

/// Why [`Fluid::step_with_sdf`] refused or stopped reading a field
#[cfg(feature = "std")]
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum FluidSdfStepRefusal {
    /// A container collider: at the start, with nothing written, or at a read
    /// during the step, which then finished without that collider. It is the
    /// one returned when a solid was refused in the same step too
    Collider(crate::world_shape_query::WalledQueryRefusal),
    /// One of the fluid's own solids, as in [`Fluid::step`]
    Body(FluidBodyRefusal),
    /// `dt <= 0`, refused before anything is written, as in [`Fluid::step`]
    NonPositiveDt(Fix128),
}

/// Why [`Fluid::with_body_in_frame`] refused a solid
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum MovingBodyRefusal {
    /// The collider has a pose of its own (position, rotation or scale); the body pose
    /// must be the only transform of a moving solid
    ColliderPose,
    /// The solid's field has walls: its density map
    /// ([`crate::fluid_boundary_map::BoundaryMap::from_sdf`]) refuses them
    Walled(crate::sdf_collider::WalledFieldRefusal),
}

/// What each stage of one [`Fluid::step`] changed in `sum_i v_i` (m/s summed over the
/// particles; times the particle mass it is momentum, N s). The stages add up to the
/// change of `sum_i v_i` over the step exactly: each is the difference of two exact sums
/// taken around that stage.
///
/// `gravity` is `n g dt` per substep. `constraints` carries the fluid pairs (pairwise,
/// conserving up to rounding), the fixed boundary particles and the density-map solids;
/// `contacts` the solids' contact reaction, friction and
/// ground resistance. `viscosity` (XSPH) and `cohesion` are pairwise
/// and conserve up to rounding. `vorticity` (confinement is not pairwise) and `damping`
/// (frame damping) are not conservative: a momentum ledger carries them as terms.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StepMomentum {
    /// Gravity
    pub gravity: Vec3Fix,
    /// Density constraints: fluid pairs, fixed boundary particles, density-map solids and
    /// the tank wall's moves inside the solver loop
    pub constraints: Vec3Fix,
    /// Contact, friction and ground resistance of the density-map solids, and the tank
    /// holding a centre after the friction
    pub contacts: Vec3Fix,
    /// XSPH viscosity
    pub viscosity: Vec3Fix,
    /// Surface tension (cohesion)
    pub cohesion: Vec3Fix,
    /// Vorticity confinement
    pub vorticity: Vec3Fix,
    /// Frame damping
    pub damping: Vec3Fix,
    /// Container colliders of [`Fluid::step_with_sdf`]
    pub colliders: Vec3Fix,
}

impl StepMomentum {
    /// Every stage zero
    pub const ZERO: Self = Self {
        gravity: Vec3Fix::ZERO,
        constraints: Vec3Fix::ZERO,
        contacts: Vec3Fix::ZERO,
        viscosity: Vec3Fix::ZERO,
        cohesion: Vec3Fix::ZERO,
        vorticity: Vec3Fix::ZERO,
        damping: Vec3Fix::ZERO,
        colliders: Vec3Fix::ZERO,
    };
}

/// Which side of an SDF the fluid keeps to
#[cfg(feature = "std")]
#[derive(Clone, Copy)]
enum ContactSide {
    /// Inside (`d <= 0`): a container
    Container,
    /// Outside (`d >= 0`): a solid
    Solid,
}

/// The contact rule of container colliders and solids: a centre on the wrong side of the
/// surface is moved back onto it along the normal (by `-d`); a container reflects its normal
/// velocity with restitution 0.5 (`v - 1.5 (v . n) n`), a solid removes it (`v - (v . n) n`);
/// `None` when the centre is on its side. `readable` is asked before each read of the field
/// (the distance, then the normal); a `false` ends the test with `None`
#[cfg(feature = "std")]
fn sdf_contact(
    sdf: &SdfCollider,
    p: Vec3Fix,
    v: Vec3Fix,
    side: ContactSide,
    mut readable: impl FnMut() -> bool,
) -> Option<(Vec3Fix, Vec3Fix)> {
    let (lx, ly, lz) = sdf.world_to_local(p);
    if !readable() {
        return None;
    }
    let dist = sdf.field.distance(lx, ly, lz) * sdf.scale_f32;
    let wrong_side = match side {
        ContactSide::Container => dist > 0.0,
        ContactSide::Solid => dist < 0.0,
    };
    if !wrong_side {
        return None;
    }
    if !readable() {
        return None;
    }
    let (nx, ny, nz) = sdf.field.normal(lx, ly, lz);
    let normal = sdf.local_normal_to_world(nx, ny, nz);
    let p = p + normal * Fix128::from_f32(-dist);
    let vn = normal * v.dot(normal);
    match side {
        // restitution 0.5, kept for the container colliders (see the fluid MODEL)
        ContactSide::Container => Some((p, v - vn * Fix128::from_ratio(15, 10))),
        // inelastic: a liquid at a solid wall keeps no normal velocity
        ContactSide::Solid => Some((p, v - vn)),
    }
}

impl core::fmt::Debug for Fluid {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("Fluid")
            .field(
                "positions",
                &format_args!("[{} items]", self.positions.len()),
            )
            .field(
                "predicted",
                &format_args!("[{} items]", self.predicted.len()),
            )
            .field(
                "velocities",
                &format_args!("[{} items]", self.velocities.len()),
            )
            .field(
                "densities",
                &format_args!("[{} items]", self.densities.len()),
            )
            .field("lambdas", &format_args!("[{} items]", self.lambdas.len()))
            .field("grid", &"<SpatialGrid>")
            .field("config", &self.config)
            .field("inv_rest_density", &self.inv_rest_density)
            .field("boundary", &format_args!("[{} items]", self.boundary.len()))
            .field("bodies", &self.body_count())
            .field("reference_gradient_sq", &self.reference_gradient_sq)
            .finish()
    }
}

// ============================================================================
// Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_fluid_creation() {
        let config = FluidConfig::default();
        let fluid = Fluid::new_block(
            Vec3Fix::from_f32(-0.5, 0.0, -0.5),
            Vec3Fix::from_f32(0.5, 1.0, 0.5),
            Fix128::from_ratio(1, 5),
            config,
        );

        assert!(fluid.particle_count() > 0, "Should create particles");
    }

    /// Small boxed block for the branch tests below (`n`^3 at the rest spacing, 2 wall
    /// layers, walls twice the block height)
    /// The rounding bound on Newton 3 between the fluid and the solids, per component, in N
    /// (MODEL "Newton 3"): each particle correction is rounded twice (by the particle volume and
    /// by the relaxation, round to nearest), at most one ulp `2^-64` m in all, for every particle
    /// on every constraint iteration of the last substep; the fluid-side total and each solid's
    /// share are then multiplied by `m / dt^2` once each (half an ulp of force apiece). The pair
    /// terms cancel exactly (the products are sign-symmetric), so nothing else separates the sides.
    fn newton_bound(f: &Fluid, frame_dt: f64) -> f64 {
        let ulp = 1.0 / 18_446_744_073_709_551_616.0_f64; // 2^-64, exact
        let dt = frame_dt / f.config.substeps as f64;
        let force_per_correction = f.config.particle_mass.to_f64() / (dt * dt);
        let count = (f.particle_count() * f.config.iterations) as f64;
        (count * force_per_correction + f.body_count() as f64 + 1.0) * ulp
    }

    /// The largest component of `v`, in N
    fn largest(v: Vec3Fix) -> f64 {
        v.x.to_f64()
            .abs()
            .max(v.y.to_f64().abs())
            .max(v.z.to_f64().abs())
    }

    fn small_boxed(config: FluidConfig, n: i64) -> Fluid {
        let sp = config.rest_spacing;
        let half = sp / Fix128::from_int(2);
        let side = Fix128::from_int(n) * sp;
        Fluid::new_block(
            Vec3Fix::new(half, half, half),
            Vec3Fix::new(side - half, side - half, side - half),
            sp,
            config,
        )
        .with_boundary(Fluid::box_boundary(
            Vec3Fix::ZERO,
            Vec3Fix::new(side, side + side, side),
            sp,
            2,
        ))
    }

    #[test]
    fn boxed_block_under_gravity_is_carried_by_the_floor() {
        // oracle: a fluid at rest on a floor is carried by its weight M g
        let config = FluidConfig::default();
        let mut f = small_boxed(config, 3);
        for _ in 0..240 {
            f.step(Fix128::from_ratio(1, 60))
                .expect("no solid of this fluid has walls");
        }
        let weight = f.particle_count() as f64 * config.particle_mass.to_f64() * 10.0;
        let support = f.boundary_force().y.to_f64() / weight;
        assert!(
            (support - 1.0).abs() < 0.05,
            "floor reaction / weight {support}"
        );
        assert!(
            f.positions.iter().all(|p| p.y > Fix128::ZERO),
            "fell through the floor"
        );
    }

    #[test]
    fn artificial_pressure_pushes_apart() {
        // C >= 0 everywhere (paper); s_corr adds a pairwise repulsion
        let a = FluidConfig {
            gravity: Vec3Fix::ZERO,
            ..FluidConfig::default()
        };
        let mut b = a;
        b.artificial_pressure = Fix128::from_ratio(1, 10);
        let mut fa = small_boxed(a, 2);
        let mut fb = small_boxed(b, 2);
        for _ in 0..10 {
            fa.step(Fix128::from_ratio(1, 60))
                .expect("no solid of this fluid has walls");
            fb.step(Fix128::from_ratio(1, 60))
                .expect("no solid of this fluid has walls");
        }
        let top = |f: &Fluid| {
            f.positions
                .iter()
                .map(|p| p.y.to_f64())
                .fold(f64::MIN, f64::max)
        };
        assert!(
            top(&fb) > top(&fa),
            "s_corr must lift the free top: {} vs {}",
            top(&fb),
            top(&fa)
        );
    }

    #[test]
    fn lattice_mass_falls_back_on_degenerate_inputs() {
        let rho = Fix128::from_int(1000);
        let s = Fix128::from_ratio(1, 10);
        assert_eq!(
            FluidConfig::lattice_mass(rho, Fix128::ZERO, s),
            rho * s * s * s
        );
        assert_eq!(
            FluidConfig::lattice_mass(rho, Fix128::ONE, Fix128::ZERO),
            Fix128::ZERO
        );
        assert!(FluidConfig::lattice_mass(rho, Fix128::from_ratio(1, 5), s) > Fix128::ZERO);
    }

    #[test]
    fn test_fluid_gravity() {
        let config = FluidConfig {
            iterations: 2,
            substeps: 1,
            ..Default::default()
        };
        let mut fluid = Fluid::new(vec![Vec3Fix::from_f32(0.0, 5.0, 0.0)], config);

        let dt = Fix128::from_ratio(1, 60);
        for _ in 0..60 {
            fluid.step(dt).expect("no solid of this fluid has walls");
        }

        let y = fluid.positions[0].y.to_f32();
        assert!(y < 5.0, "Particle should fall under gravity");
    }

    /// radial quadrature over the ball of radius h with the given integrand
    fn ball_integral(h: Fix128, f: impl Fn(Fix128) -> Fix128) -> f64 {
        let n = 4000i64;
        let dr = h / Fix128::from_int(n);
        let mut sum = 0.0;
        for i in 0..n {
            let r = dr * (Fix128::from_int(i) + Fix128::from_ratio(1, 2));
            sum += (f(r) * Fix128::from_int(4) * Fix128::PI * r * r * dr).to_f64();
        }
        sum
    }

    #[test]
    fn poly6_integrates_to_one_over_its_support() {
        for h in [
            Fix128::from_ratio(1, 5),
            Fix128::from_ratio(3, 2),
            Fix128::ONE,
        ] {
            let v = ball_integral(h, |r| poly6(r * r, h));
            assert!((v - 1.0).abs() < 1e-4, "h = {}: {v}", h.to_f64());
        }
    }

    #[test]
    fn poly6_has_compact_support() {
        let h = Fix128::from_ratio(1, 5);
        for k in [10, 11, 15, 30] {
            let r = h * Fix128::from_ratio(k, 10);
            assert_eq!(poly6(r * r, h), Fix128::ZERO, "r = {k}/10 h");
        }
    }

    #[test]
    fn spiky_gradient_matches_its_closed_form() {
        let h = Fix128::from_ratio(1, 5);
        let hf = 0.2f64;
        for k in 1..10 {
            let r = h * Fix128::from_ratio(k, 10);
            let d = hf - r.to_f64();
            let h6 = hf * hf * hf * hf * hf * hf;
            let want = -45.0 / (core::f64::consts::PI * h6) * d * d;
            let got = spiky_grad(r, h).to_f64();
            assert!(got < 0.0, "gradient points inward");
            assert!(
                ((got - want) / want).abs() < 1e-9,
                "k = {k}: {got} vs {want}"
            );
        }
        assert_eq!(spiky_grad(h, h), Fix128::ZERO);
        assert_eq!(spiky_grad(h * Fix128::from_ratio(3, 2), h), Fix128::ZERO);
        assert_eq!(spiky_grad(Fix128::ZERO, h), Fix128::ZERO);
        // closed form: integral of |grad W| over the ball is 6 / h
        let v = ball_integral(h, |r| -spiky_grad(r, h));
        assert!((v - 6.0 / hf).abs() / (6.0 / hf) < 1e-3, "{v}");
    }

    #[test]
    fn test_poly6_kernel() {
        let h = Fix128::from_ratio(1, 5);
        let zero = poly6(Fix128::ZERO, h);
        assert!(zero > Fix128::ZERO, "Poly6 at r=0 should be positive");

        let far = poly6(h * h, h);
        assert!(
            far.is_zero() || far <= Fix128::ZERO,
            "Poly6 at r=h should be zero"
        );
    }

    #[test]
    fn test_spatial_grid() {
        let mut grid = SpatialGrid::new(Fix128::from_ratio(1, 5), 32);
        grid.insert(0, Vec3Fix::ZERO);
        grid.insert(1, Vec3Fix::from_f32(0.1, 0.0, 0.0));
        grid.insert(2, Vec3Fix::from_f32(10.0, 0.0, 0.0));
        grid.build();

        let mut neighbors = Vec::new();
        grid.query_neighbors_into(Vec3Fix::ZERO, &mut neighbors);
        assert!(neighbors.contains(&0), "Should find self");
        assert!(neighbors.contains(&1), "Should find nearby particle");
    }

    /// 原点中心の単位球 SDF (f32 sqrt のみ、det_math gate 対象外)
    #[cfg(feature = "std")]
    fn unit_sphere_collider() -> crate::sdf_collider::SdfCollider {
        use crate::sdf_collider::{ClosureSdf, SdfCollider};
        let field = ClosureSdf::new(
            |x, y, z| (x * x + y * y + z * z).sqrt() - 1.0,
            |x, y, z| {
                let len = (x * x + y * y + z * z).sqrt();
                if len > 1e-6 {
                    (x / len, y / len, z / len)
                } else {
                    (0.0, 1.0, 0.0)
                }
            },
        );
        SdfCollider::new_static(
            Box::new(field),
            Vec3Fix::ZERO,
            crate::math::QuatFix::IDENTITY,
        )
        .expect("a field without walls or with positive clearance")
    }

    /// Static solid from an exact SDF and its unit normal, both in world space
    #[cfg(feature = "std")]
    fn static_solid(
        d: impl Fn(f32, f32, f32) -> f32 + Send + Sync + 'static,
        n: impl Fn(f32, f32, f32) -> (f32, f32, f32) + Send + Sync + 'static,
    ) -> crate::sdf_collider::SdfCollider {
        use crate::sdf_collider::{ClosureSdf, SdfCollider};
        SdfCollider::new_static(
            Box::new(ClosureSdf::new(d, n)),
            Vec3Fix::ZERO,
            crate::math::QuatFix::IDENTITY,
        )
        .expect("a field without walls or with positive clearance")
    }

    #[cfg(feature = "std")]
    #[test]
    fn a_floor_and_walls_as_two_solids_carry_the_weight_and_balance_the_fluid_side() {
        // oracle: a block at rest in a square well, its floor one density-map solid and its
        // four side walls another, is carried by its weight M g (the walls carry no vertical
        // load at rest); the solids' forces sum to minus the fluid-side total (Newton 3, the
        // particles at the foot of a wall go through the two-solid split); at no frame is a
        // particle centre inside a solid (the contact with the map solids)
        let config = FluidConfig {
            iterations: 4,
            ..FluidConfig::default()
        };
        let sp = config.rest_spacing;
        let h = config.kernel_radius;
        let half = sp / Fix128::from_int(2);
        let side = Fix128::from_int(3) * sp;
        let w = side.to_f64() as f32;
        let floor = static_solid(|_, y, _| y, |_, _, _| (0.0, 1.0, 0.0));
        // distance to the nearest side wall of the well [0, w]^2 in x and z
        let walls = static_solid(
            move |x, _, z| x.min(w - x).min(z).min(w - z),
            move |x, _, z| {
                let m = x.min(w - x).min(z).min(w - z);
                if m == x {
                    (1.0, 0.0, 0.0)
                } else if m == w - x {
                    (-1.0, 0.0, 0.0)
                } else if m == z {
                    (0.0, 0.0, 1.0)
                } else {
                    (0.0, 0.0, -1.0)
                }
            },
        );
        let lo = Vec3Fix::new(-h, -h, -h);
        let hi = Vec3Fix::new(side + h, side + h, side + h);
        let mut f = Fluid::new_block(
            Vec3Fix::new(half, half, half),
            Vec3Fix::new(side - half, side - half, side - half),
            sp,
            config,
        )
        .with_sdf_body(floor, lo, hi)
        .expect("the solid has no walls")
        .with_sdf_body(walls, lo, hi)
        .expect("the solid has no walls");
        assert_eq!(f.body_count(), 2);
        assert!(f.body_forces().is_empty(), "no force before the first step");
        let frames = 240;
        let mut carried = 0.0;
        let mut newton = 0.0_f64;
        let wd = side.to_f64();
        for frame in 0..frames {
            f.step(Fix128::from_ratio(1, 60))
                .expect("no solid of this fluid has walls");
            let bf = f.body_forces();
            assert_eq!(bf.len(), 2);
            // no centre inside either solid at any frame (the contact puts it back on the
            // surface; 1e-6 m covers the f32 distance the contact reads)
            let deepest = f
                .positions
                .iter()
                .map(|p| {
                    let (x, y, z) = (p.x.to_f64(), p.y.to_f64(), p.z.to_f64());
                    y.min(x).min(z).min(wd - x).min(wd - z)
                })
                .fold(f64::MAX, f64::min);
            assert_eq!(
                f.contact_left_inside(),
                0,
                "frame {frame}: the contact passes ran out"
            );
            assert!(
                deepest > -1e-6,
                "frame {frame}: a particle is {} m inside a solid",
                -deepest
            );
            let sum = bf[0] + bf[1] + f.boundary_force();
            let bound = newton_bound(&f, 1.0 / 60.0);
            assert!(
                largest(sum) <= bound,
                "frame {frame}: Newton 3 {} N over the rounding bound {bound} N",
                largest(sum)
            );
            newton = newton.max(largest(sum) / bound);
            if frame >= frames - 60 {
                carried += -(bf[0].y + bf[1].y).to_f64() / 60.0;
            }
        }
        eprintln!("two solids: Newton 3 largest |sum| / rounding bound = {newton}");
        let weight = f.particle_count() as f64 * config.particle_mass.to_f64() * 10.0;
        assert!(
            (carried / weight - 1.0).abs() < 0.05,
            "weight carried by the solids / M g = {}",
            carried / weight
        );
    }

    #[cfg(feature = "std")]
    #[test]
    fn the_contact_with_a_map_solid_is_its_reaction() {
        // oracle: momentum balance of the fluid over one frame with one substep, no damping
        // and no vorticity confinement (the other velocity terms are pairwise and cancel):
        // sum m dv = M g dt + F dt, F the force the solids exerted on the fluid
        // (`boundary_force`, corrections and contacts); a block dropped onto a floor solid,
        // so the contact acts in the first frames
        let config = FluidConfig {
            substeps: 1,
            damping_rate: DampingRate::NONE,
            vorticity_strength: Fix128::ZERO,
            ..FluidConfig::default()
        };
        let sp = config.rest_spacing;
        let h = config.kernel_radius;
        let lift = sp * Fix128::from_int(2);
        let floor = static_solid(|_, y, _| y, |_, _, _| (0.0, 1.0, 0.0));
        let mut f = Fluid::new_block(
            Vec3Fix::new(Fix128::ZERO, lift, Fix128::ZERO),
            Vec3Fix::new(
                sp * Fix128::from_int(2),
                lift + sp * Fix128::from_int(2),
                sp * Fix128::from_int(2),
            ),
            sp,
            config,
        )
        .with_sdf_body(
            floor,
            Vec3Fix::new(-h, -h, -h),
            Vec3Fix::new(sp * Fix128::from_int(4), h, sp * Fix128::from_int(4)),
        )
        .expect("the solid has no walls");
        let m = config.particle_mass.to_f64();
        let dt = 1.0 / 60.0;
        let mut contacts = 0;
        let mut newton = 0.0_f64;
        for frame in 0..90 {
            let before: Vec<Vec3Fix> = f.velocities.clone();
            let lowest_before = f
                .positions
                .iter()
                .map(|p| p.y.to_f64())
                .fold(f64::MAX, f64::min);
            f.step(Fix128::from_ratio(1, 60))
                .expect("no solid of this fluid has walls");
            let mut dp = [0.0; 3];
            for (a, b) in f.velocities.iter().zip(&before) {
                let d = *a - *b;
                dp[0] += m * d.x.to_f64();
                dp[1] += m * d.y.to_f64();
                dp[2] += m * d.z.to_f64();
            }
            let fb = f.boundary_force();
            let weight = f.particle_count() as f64 * m * config.gravity.y.to_f64();
            let expect = [
                fb.x.to_f64() * dt,
                (weight + fb.y.to_f64()) * dt,
                fb.z.to_f64() * dt,
            ];
            let scale = (weight * dt).abs();
            for k in 0..3 {
                assert!(
                    (dp[k] - expect[k]).abs() <= 1e-6 * scale,
                    "frame {frame} axis {k}: dp {} vs {}",
                    dp[k],
                    expect[k]
                );
            }
            // the solid's force is minus the fluid-side total
            let sum = f.body_forces()[0] + fb;
            let bound = newton_bound(&f, dt);
            assert!(
                largest(sum) <= bound,
                "frame {frame}: Newton 3 {} N over the rounding bound {bound} N",
                largest(sum)
            );
            newton = newton.max(largest(sum) / bound);
            let lowest = f
                .positions
                .iter()
                .map(|p| p.y.to_f64())
                .fold(f64::MAX, f64::min);
            assert!(
                lowest > -1e-6,
                "frame {frame}: a centre at y = {lowest} is inside the floor"
            );
            if lowest_before > 1e-6 && lowest < 1e-5 {
                contacts += 1;
            }
        }
        eprintln!("contact: Newton 3 largest |sum| / rounding bound = {newton}");
        assert!(contacts > 0, "the block never reached the floor");
    }

    /// 単位球からの符号付き距離 (f32 oracle)
    #[cfg(feature = "std")]
    fn sphere_dist(p: Vec3Fix) -> f32 {
        let (x, y, z) = p.to_f32();
        (x * x + y * y + z * z).sqrt() - 1.0
    }

    #[cfg(feature = "std")]
    #[test]
    fn step_with_sdf_contains_fluid_particles_inside_unit_sphere() {
        // kernel 半径 0.2 より離した 3 粒子 (相互作用なし) を球内に置き、重力で落とす
        // fluid の SDF は「容器」: 外に出た粒子 (dist > 0) を表面へ戻し法線速度を反射
        let make = || {
            Fluid::new(
                vec![
                    Vec3Fix::from_f32(0.0, 0.5, 0.0),
                    Vec3Fix::from_f32(0.3, 0.2, 0.0),
                    Vec3Fix::from_f32(-0.3, 0.1, 0.3),
                ],
                FluidConfig::default(),
            )
        };
        let sphere = [unit_sphere_collider()];
        let mut fluid = make();
        let dt = Fix128::from_ratio(1, 60);
        let mut max_dist = f32::MIN;
        for frame in 0..120 {
            fluid
                .step_with_sdf(dt, &sphere)
                .expect("nothing in this scene is refused");
            for (i, p) in fluid.positions.iter().enumerate() {
                let d = sphere_dist(*p);
                max_dist = max_dist.max(d);
                assert!(
                    d <= 1e-3,
                    "frame {frame} particle {i} escaped sphere: dist {d}"
                );
            }
        }
        // 実際に壁に当たっている (2 s で 20 m 落ちるはずが半径 1 の球内)
        assert!(
            max_dist > -0.05,
            "never reached the wall: max dist {max_dist}"
        );
        for (i, p) in fluid.positions.iter().enumerate() {
            let (_, y, _) = p.to_f32();
            assert!(y >= -1.0 - 1e-3, "particle {i} below sphere bottom: y {y}");
        }

        // SDF なしでは粒子は落下して球外へ
        let mut free = make();
        for _ in 0..120 {
            free.step(dt).expect("no solid of this fluid has walls");
        }
        for (i, p) in free.positions.iter().enumerate() {
            let d = sphere_dist(*p);
            assert!(d > 1.0, "particle {i} should have fallen out: dist {d}");
        }

        // collider が空なら step と bit 一致
        let mut a = make();
        let mut b = make();
        for _ in 0..10 {
            a.step_with_sdf(dt, &[])
                .expect("nothing in this scene is refused");
            b.step(dt).expect("no solid of this fluid has walls");
        }
        assert_eq!(a.positions, b.positions);
        assert_eq!(a.velocities, b.velocities);
    }
}

/// Periodic axes in the library's own tests (the integration oracles live in
/// `tests/analytic_fluid_periodic.rs`); every expected value is written from the definition,
/// with ranges and offsets that are exact binary fractions so no comparison sits on a
/// rounding edge.
/// The refusals of solids and containers whose fields gain walls with no
/// clearance after they were accepted (contract: `check_solids_refusal`,
/// `step` and `step_with_sdf`'s # Errors).
#[cfg(all(test, feature = "std"))]
mod walled_solid_tests {
    use super::*;
    use crate::math::QuatFix;
    use crate::sdf_collider::{SdfCollider, SdfField, WalledFieldRefusal};
    use std::sync::atomic::{AtomicU32, Ordering};
    use std::sync::Arc;

    /// A sphere of radius 0.2 whose declared wall clearance the test sets.
    struct Switched(Arc<AtomicU32>);

    impl SdfField for Switched {
        fn distance(&self, x: f32, y: f32, z: f32) -> f32 {
            (x * x + y * y + z * z).sqrt() - 0.2
        }
        fn normal(&self, x: f32, y: f32, z: f32) -> (f32, f32, f32) {
            let len = (x * x + y * y + z * z).sqrt().max(1.0e-6);
            (x / len, y / len, z / len)
        }
        fn wall_clearance(&self) -> f32 {
            f32::from_bits(self.0.load(Ordering::SeqCst))
        }
    }

    fn switched() -> (SdfCollider, Arc<AtomicU32>) {
        let handle = Arc::new(AtomicU32::new(f32::INFINITY.to_bits()));
        let collider = SdfCollider::new_static(
            Box::new(Switched(Arc::clone(&handle))),
            Vec3Fix::ZERO,
            QuatFix::IDENTITY,
        )
        .expect("no walls");
        (collider, handle)
    }

    fn fluid_with_solid() -> (Fluid, Arc<AtomicU32>) {
        let (solid, handle) = switched();
        let fluid = Fluid::new(
            vec![Vec3Fix::from_f32(0.0, 0.6, 0.0)],
            FluidConfig::default(),
        )
        .with_sdf_body(
            solid,
            Vec3Fix::from_f32(-0.5, -0.5, -0.5),
            Vec3Fix::from_f32(0.5, 0.5, 0.5),
        )
        .expect("the field has no walls");
        (fluid, handle)
    }

    #[test]
    fn a_solid_that_gains_walls_with_no_clearance_is_refused_by_index_before_a_step() {
        let (mut fluid, handle) = fluid_with_solid();
        assert_eq!(fluid.check_solids_refusal(), Ok(()));
        handle.store(0.0f32.to_bits(), Ordering::SeqCst);
        let want = FluidBodyRefusal {
            body: 0,
            refusal: WalledFieldRefusal::NoClearance { clearance: 0.0 },
        };
        let before = fluid.positions.clone();
        assert_eq!(fluid.check_solids_refusal(), Err(want));
        assert_eq!(
            fluid.step(Fix128::from_ratio(1, 60)),
            Err(FluidStepRefusal::Body(want))
        );
        assert_eq!(
            FluidStepRefusal::Body(want).to_string(),
            want.to_string(),
            "a solid's refusal reads as the solid's own"
        );
        assert_eq!(
            fluid.step_with_sdf(Fix128::from_ratio(1, 60), &[]),
            Err(FluidSdfStepRefusal::Body(want))
        );
        assert_eq!(
            fluid.positions, before,
            "a refusal at the start writes nothing"
        );
        assert!(want.to_string().starts_with("fluid solid 0: "));
    }

    #[test]
    fn a_container_that_gains_walls_with_no_clearance_is_refused_by_index_before_a_step() {
        let mut fluid = Fluid::new(
            vec![Vec3Fix::from_f32(0.0, 0.6, 0.0)],
            FluidConfig::default(),
        );
        let (plain, _) = switched();
        let (container, handle) = switched();
        let colliders = [plain, container];
        let dt = Fix128::from_ratio(1, 60);
        assert_eq!(fluid.step_with_sdf(dt, &colliders), Ok(()));
        handle.store(0.0f32.to_bits(), Ordering::SeqCst);
        let before = fluid.positions.clone();
        assert_eq!(
            fluid.step_with_sdf(dt, &colliders),
            Err(FluidSdfStepRefusal::Collider(
                crate::world_shape_query::WalledQueryRefusal {
                    collider: 1,
                    refusal: WalledFieldRefusal::NoClearance { clearance: 0.0 },
                }
            ))
        );
        assert_eq!(
            fluid.positions, before,
            "a refusal at the start writes nothing"
        );
    }
}

#[cfg(test)]
mod periodic_tests {
    use super::*;

    fn r(n: i64, d: i64) -> Fix128 {
        Fix128::from_ratio(n, d)
    }

    #[test]
    fn an_empty_or_reversed_range_is_not_a_period() {
        assert!(PeriodicAxis::new(r(1, 2), r(1, 2)).is_none());
        assert!(PeriodicAxis::new(Fix128::ONE, Fix128::ZERO).is_none());
        let a = PeriodicAxis::new(Fix128::ZERO, Fix128::ONE).expect("hi > lo is a period");
        assert_eq!((a.lo(), a.hi()), (Fix128::ZERO, Fix128::ONE));
    }

    #[test]
    fn the_shifts_are_every_whole_period_within_reach_edges_included_and_excluded() {
        // range [0, 1/8), reach 5/16, c = 1/16: the condition
        // `lo - reach <= c + k/8 < hi + reach` is `-5/16 <= 1/16 + k/8 < 7/16`, so
        // k = -3 (c + s = -5/16, the lower edge, included) .. k = 2; k = 3 gives exactly
        // 7/16 and is excluded
        let a = PeriodicAxis::new(Fix128::ZERO, r(1, 8)).expect("period");
        let mut out = Vec::new();
        a.shifts_within(r(1, 16), r(5, 16), &mut out);
        let expected: Vec<Fix128> = (-3..=2).map(|k| r(k, 8)).collect();
        assert_eq!(out, expected);
        // a point in the middle of a long range has only its own copy
        let b = PeriodicAxis::new(Fix128::ZERO, Fix128::ONE).expect("period");
        b.shifts_within(r(1, 2), r(1, 4), &mut out);
        assert_eq!(out, vec![Fix128::ZERO]);
        // near the top: one copy below, k = -1 (c - 1 = -1/8 >= -1/4)
        b.shifts_within(r(7, 8), r(1, 4), &mut out);
        assert_eq!(out, vec![-Fix128::ONE, Fix128::ZERO]);
    }

    #[test]
    fn wrapping_brings_positions_back_into_the_range_and_leaves_open_axes_alone() {
        let cfg = FluidConfig {
            periodic: [PeriodicAxis::new(Fix128::ZERO, Fix128::ONE), None, None],
            ..FluidConfig::default()
        };
        let five = Fix128::from_int(5);
        let mut fluid = Fluid::new(
            vec![
                Vec3Fix::new(r(5, 4), five, Fix128::ZERO), // one period above: 1/4
                Vec3Fix::new(r(-1, 4), five, Fix128::ZERO), // below lo: 3/4
                Vec3Fix::new(r(17, 8), five, Fix128::ZERO), // two periods above: 1/8
                Vec3Fix::new(Fix128::ONE, five, Fix128::ZERO), // hi itself is outside: 0
            ],
            cfg,
        );
        fluid.wrap_periodic();
        let xs: Vec<Fix128> = fluid.positions.iter().map(|p| p.x).collect();
        assert_eq!(xs, vec![r(1, 4), r(3, 4), r(1, 8), Fix128::ZERO]);
        assert!(fluid.positions.iter().all(|p| p.y == five));
        assert_eq!(fluid.positions, fluid.predicted);
    }

    #[test]
    fn wrapping_acts_on_every_periodic_axis_each_with_its_own_range() {
        // x in [0, 1), y in [0, 2), z in [-1, 1): each coordinate outside its range comes
        // back by a whole number of its own period (expected values by hand); with x open
        // and only y, z periodic, x is left alone and y, z still wrap
        let all = FluidConfig {
            periodic: [
                PeriodicAxis::new(Fix128::ZERO, Fix128::ONE),
                PeriodicAxis::new(Fix128::ZERO, Fix128::from_int(2)),
                PeriodicAxis::new(-Fix128::ONE, Fix128::ONE),
            ],
            ..FluidConfig::default()
        };
        let mut fluid = Fluid::new(
            vec![
                Vec3Fix::new(r(5, 4), r(-1, 2), r(3, 2)), // -> (1/4, 3/2, -1/2)
                Vec3Fix::new(r(-1, 4), r(5, 2), r(-3, 2)), // -> (3/4, 1/2, 1/2)
            ],
            all,
        );
        fluid.wrap_periodic();
        assert_eq!(
            fluid.positions,
            vec![
                Vec3Fix::new(r(1, 4), r(3, 2), r(-1, 2)),
                Vec3Fix::new(r(3, 4), r(1, 2), r(1, 2)),
            ]
        );
        assert_eq!(fluid.positions, fluid.predicted);

        let yz = FluidConfig {
            periodic: [None, all.periodic[1], all.periodic[2]],
            ..FluidConfig::default()
        };
        let mut fluid = Fluid::new(vec![Vec3Fix::new(r(5, 4), r(9, 2), r(5, 2))], yz);
        fluid.wrap_periodic();
        // x stays 5/4; y 9/2 - 2 * 2 = 1/2; z 5/2 - 2 * 2 = 1/2
        assert_eq!(
            fluid.positions,
            vec![Vec3Fix::new(r(5, 4), r(1, 2), r(1, 2))]
        );
        assert_eq!(fluid.positions, fluid.predicted);
    }

    #[test]
    fn a_particle_at_a_corner_of_three_periodic_axes_has_seven_images_at_whole_periods() {
        // h = 1/5 (default), range [0, 1) on all three axes: at c = 1/16 each axis has the
        // shifts {0, +1} (1/16 + 1 < 1 + 1/5, 1/16 - 1 < -1/5), so 2^3 - 1 = 7 images; a
        // particle at the centre has none
        let axis = PeriodicAxis::new(Fix128::ZERO, Fix128::ONE);
        let cfg = FluidConfig {
            periodic: [axis, axis, axis],
            ..FluidConfig::default()
        };
        let c = r(1, 16);
        let mut fluid = Fluid::new(
            vec![
                Vec3Fix::new(c, c, c),
                Vec3Fix::new(r(1, 2), r(1, 2), r(1, 2)),
            ],
            cfg,
        );
        fluid.rebuild_grid();
        assert_eq!(fluid.images.len(), 7);
        let base_count = fluid.particle_count();
        for (k, &(e, shift)) in fluid.images.iter().enumerate() {
            assert_eq!(e, 0, "every image is of the corner particle");
            for s in [shift.x, shift.y, shift.z] {
                assert!(s.is_zero() || s == Fix128::ONE, "a whole period: {s:?}");
            }
            assert_eq!(
                fluid.predicted_point(base_count + k),
                Vec3Fix::new(c, c, c) + shift,
                "an image sits at its particle plus its shift"
            );
            assert_eq!(fluid.entry_base(base_count + k), 0);
        }
    }

    #[test]
    fn a_fully_periodic_lattice_has_rest_density_everywhere() {
        // 4^3 lattice at the rest spacing s = 1/10 in a period of 4 s on every axis: each
        // particle sees the infinite lattice, and `lattice_mass` makes that sum rho_0
        // (offsets with |n|^2 >= 4, i.e. r >= h = 2 s, carry W = 0, so the copies at +-2 s
        // of the same particle add nothing). One substep, one iteration, no gravity and no
        // later terms: the density is read once on the unmoved lattice.
        let s = r(1, 10);
        let l = s * Fix128::from_int(4);
        let axis = PeriodicAxis::new(Fix128::ZERO, l);
        let cfg = FluidConfig {
            periodic: [axis, axis, axis],
            substeps: 1,
            iterations: 1,
            gravity: Vec3Fix::ZERO,
            viscosity: Fix128::ZERO,
            surface_tension: Fix128::ZERO,
            vorticity_strength: Fix128::ZERO,
            artificial_pressure: Fix128::ZERO,
            ..FluidConfig::default()
        };
        let half = s / Fix128::from_int(2);
        let mut pos = Vec::new();
        for i in 0..4 {
            for j in 0..4 {
                for k in 0..4 {
                    pos.push(Vec3Fix::new(
                        half + s * Fix128::from_int(i),
                        half + s * Fix128::from_int(j),
                        half + s * Fix128::from_int(k),
                    ));
                }
            }
        }
        let mut fluid = Fluid::new(pos, cfg);
        fluid
            .step(r(1, 60))
            .expect("no solid of this fluid has walls");
        for d in &fluid.densities {
            let ratio = (*d / cfg.rest_density).to_f64();
            assert!((ratio - 1.0).abs() < 1e-12, "rho / rho_0 = {ratio}");
        }
    }
}

/// The neighbour grid's size: it grows to give every entry its own cell, and the result
/// does not depend on the size (a grid that is too small clamps far entries into its
/// border cells, which is still correct, only slower).
///
/// Occupancy bound (derived): the cell of `x` is `floor(x / h) + m`
/// (`SpatialGrid::axis_cell`, src/spatial.rs: `(x * inv_cell_size).hi`, the floor), so cells
/// are half-open `[k h, (k + 1) h)` (up to the rounding of `1 / h`, far below the spacing).
/// A lattice of spacing `s = h / 2` puts exactly 2 points per axis in such a cell, 8 per
/// cell; with closed cells it would be 3 per axis, 27. Fluid and boundary particles are
/// separate lattices (a boundary point that coincides with a fluid point counts in both),
/// so a cell that two lattices reach holds at most 16. The scenes below are single
/// lattices (bound 8).
#[cfg(test)]
mod grid_tests {
    use super::*;

    fn r(n: i64, d: i64) -> Fix128 {
        Fix128::from_ratio(n, d)
    }

    /// A block of `nx x 4 x 4` particles at spacing `1/10` from `x_lo` (cell side 1/5)
    fn block(x_lo: Fix128, nx: i64) -> Vec<Vec3Fix> {
        let s = r(1, 10);
        let half = r(1, 20);
        let mut pos = Vec::new();
        for i in 0..nx {
            for j in 0..4 {
                for k in 0..4 {
                    pos.push(Vec3Fix::new(
                        x_lo + half + s * Fix128::from_int(i),
                        half + s * Fix128::from_int(j),
                        half + s * Fix128::from_int(k),
                    ));
                }
            }
        }
        pos
    }

    fn quiet(periodic: [Option<PeriodicAxis>; 3]) -> FluidConfig {
        FluidConfig {
            periodic,
            gravity: Vec3Fix::ZERO,
            ..FluidConfig::default()
        }
    }

    /// Run `frames` frames with the grown grid and with the initial fixed one; return both
    fn twins(pos: Vec<Vec3Fix>, cfg: FluidConfig, frames: usize) -> (Fluid, Fluid) {
        let mut grown = Fluid::new(pos.clone(), cfg);
        let mut fixed = Fluid::new(pos, cfg);
        fixed.max_grid_dim = INITIAL_GRID_DIM;
        for _ in 0..frames {
            grown
                .step(r(1, 60))
                .expect("no solid of this fluid has walls");
            fixed
                .step(r(1, 60))
                .expect("no solid of this fluid has walls");
        }
        (grown, fixed)
    }

    #[test]
    fn the_grid_size_does_not_change_the_result_inside_or_outside_the_initial_extent() {
        // the initial grid spans +-16 cells of 1/5 = +-3.2 around the origin; the second
        // block runs from 2.4 to 4.4, beyond it
        for (x_lo, label) in [(r(-1, 1), "inside"), (r(12, 5), "outside")] {
            let (grown, fixed) = twins(block(x_lo, 20), quiet([None, None, None]), 3);
            let compared = grown.positions.len();
            assert!(compared > 0);
            assert_eq!(grown.positions, fixed.positions, "{label}: positions");
            assert_eq!(grown.velocities, fixed.velocities, "{label}: velocities");
            assert_eq!(grown.densities, fixed.densities, "{label}: densities");
        }
    }

    #[test]
    fn a_block_beyond_the_initial_extent_gets_one_lattice_cell_per_grid_cell() {
        // block x in [2.4, 4.4): before growing, every particle beyond 3.2 shares the border
        // cells; after, no cell holds more than the single-lattice bound 8
        let mut fluid = Fluid::new(block(r(12, 5), 20), quiet([None, None, None]));
        fluid.rebuild_grid();
        let (largest, occupied) = fluid.grid.occupancy();
        println!("grown: largest {largest}, occupied cells {occupied}");
        assert!(largest >= 1 && occupied > 0, "the grid holds the block");
        assert!(
            largest <= 8,
            "one lattice: at most 8 per cell, got {largest}"
        );
        let mut fixed = Fluid::new(block(r(12, 5), 20), quiet([None, None, None]));
        fixed.max_grid_dim = INITIAL_GRID_DIM;
        fixed.rebuild_grid();
        let (largest_fixed, _) = fixed.grid.occupancy();
        println!("initial grid: largest {largest_fixed}");
        assert!(
            largest_fixed > 8,
            "the scene does need the growth: {largest_fixed}"
        );
    }

    #[test]
    fn periodic_images_are_inside_the_grown_grid() {
        // periodic x range [16/5, 4) (cells 16..19), lattice fully periodic: the images of
        // the first two layers sit in [4, 4.2), cell 20; a grid sized without them would
        // put them in the border cell with the last two base layers (16 per cell)
        let lo = r(16, 5);
        let axis = PeriodicAxis::new(lo, Fix128::from_int(4));
        let mut fluid = Fluid::new(block(lo, 8), quiet([axis, None, None]));
        fluid.rebuild_grid();
        assert!(!fluid.images.is_empty(), "the scene has images");
        let (largest, occupied) = fluid.grid.occupancy();
        println!(
            "periodic: {} images, largest {largest}, occupied cells {occupied}",
            fluid.images.len()
        );
        assert!(largest >= 1 && occupied > 0);
        assert!(
            largest <= 8,
            "images have their own cells: largest {largest}"
        );
    }
}

/// One step of friction against numbers worked out by hand (contract:
/// `Fluid::set_body_friction`, `Fluid::body_friction_impulses`, MODEL "friction at the
/// solids"; the scenes over time are in `tests/analytic_fluid_friction.rs`).
///
/// One substep of `dt` = 1/128 s, `g` = 8 m/s^2, `m` = 1/8 kg, coefficient 1/2, level ground:
/// the ground takes the whole fall `g dt` = 1/16 m/s, so friction may take 1/32 m/s. Every
/// number is a binary fraction. The point is far from the box of the density map, so the
/// contact alone holds it.
#[cfg(all(test, feature = "std"))]
mod friction_tests {
    use super::*;
    use crate::fluid_boundary_map::BodyFrame;
    use crate::math::QuatFix;
    use crate::sdf_collider::{ClosureSdf, SdfCollider};

    fn over(n: i64, d: i64) -> Fix128 {
        Fix128::from_ratio(n, d)
    }

    fn along_x(x: Fix128) -> Vec3Fix {
        Vec3Fix::new(x, Fix128::ZERO, Fix128::ZERO)
    }

    /// Equal up to 16 units in the last place: the square root and the division in the
    /// friction may each round, everything else is exact here
    fn assert_near(what: &str, got: Vec3Fix, want: Vec3Fix) {
        let allowed = Fix128::from_raw(0, 16);
        let off = got - want;
        for part in [off.x, off.y, off.z] {
            assert!(
                part <= allowed && -part <= allowed,
                "{what}: {got:?}, expected {want:?}"
            );
        }
    }

    fn ground() -> SdfCollider {
        SdfCollider::new_static(
            Box::new(ClosureSdf::new(|_, y, _| y, |_, _, _| (0.0, 1.0, 0.0))),
            Vec3Fix::ZERO,
            QuatFix::IDENTITY,
        )
        .expect("a field without walls")
    }

    /// Particle 0 at `start` with `velocity`; particle 1 one metre above it, in the air, with
    /// 1 m/s along x
    fn scene(start: Vec3Fix, velocity: Vec3Fix) -> Fluid {
        let config = FluidConfig {
            substeps: 1,
            gravity: Vec3Fix::from_int(0, -8, 0),
            particle_mass: over(1, 8),
            viscosity: Fix128::ZERO,
            surface_tension: Fix128::ZERO,
            vorticity_strength: Fix128::ZERO,
            ..FluidConfig::default()
        };
        let mut fluid = Fluid::new(vec![start, start + Vec3Fix::from_int(0, 1, 0)], config);
        fluid.velocities[0] = velocity;
        fluid.velocities[1] = along_x(Fix128::ONE);
        fluid
    }

    fn corners() -> (Vec3Fix, Vec3Fix) {
        let q = over(1, 4);
        (Vec3Fix::new(-q, -q, -q), Vec3Fix::new(q, q, q))
    }

    fn half() -> FrictionCoefficient {
        FrictionCoefficient::new(over(1, 2)).expect("not negative")
    }

    /// One step on static ground with coefficient 1/2, from (1, 0, 2)
    fn slid(speed: Fix128) -> Fluid {
        let (lo, hi) = corners();
        let mut fluid = scene(Vec3Fix::from_int(1, 0, 2), along_x(speed))
            .with_sdf_body(ground(), lo, hi)
            .expect("no walls");
        assert!(fluid.set_body_friction(0, half()));
        fluid.step(over(1, 128)).expect("no walls");
        // the particle in the air fell and lost nothing
        assert_near(
            "in the air",
            fluid.velocities[1],
            Vec3Fix::new(Fix128::ONE, over(-1, 16), Fix128::ZERO),
        );
        fluid
    }

    #[test]
    fn a_negative_coefficient_is_refused_by_value_and_a_solid_keeps_its_own() {
        let negative = over(-1, 2);
        assert_eq!(
            FrictionCoefficient::new(negative),
            Err(NegativeFriction(negative))
        );
        assert_eq!(
            NegativeFriction(negative).to_string(),
            "a friction coefficient of -0.5 is negative"
        );
        assert_eq!(
            FrictionCoefficient::new(Fix128::ZERO),
            Ok(FrictionCoefficient::NONE)
        );
        assert_eq!(half().value(), over(1, 2));

        let (lo, hi) = corners();
        let mut fluid = scene(Vec3Fix::ZERO, Vec3Fix::ZERO)
            .with_sdf_body(ground(), lo, hi)
            .expect("no walls");
        assert_eq!(fluid.body_friction(0), Some(FrictionCoefficient::NONE));
        assert!(!fluid.set_body_friction(1, half()));
        assert_eq!(fluid.body_friction(0), Some(FrictionCoefficient::NONE));
        assert!(fluid.set_body_friction(0, half()));
        assert_eq!(fluid.body_friction(0), Some(half()));
        assert_eq!(fluid.body_friction(1), None);
    }

    /// oracle (by hand): 1 m/s becomes 31/32, the ground gets the lost `m v` and `m g dt`
    #[test]
    fn a_sliding_point_loses_mu_g_dt_and_the_ground_receives_it() {
        let fluid = slid(Fix128::ONE);
        assert_near("velocity", fluid.velocities[0], along_x(over(31, 32)));
        assert_near(
            "position",
            fluid.positions[0],
            Vec3Fix::from_int(1, 0, 2) + along_x(over(31, 32 * 128)),
        );
        let friction = fluid.body_friction_impulses()[0];
        assert_near("impulse", friction.impulse, along_x(over(1, 256)));
        assert_near("push", along_x(friction.push), along_x(over(1, 128)));
        assert_near(
            "whole impulse",
            fluid.body_impulses()[0],
            Vec3Fix::new(over(1, 256), over(-1, 128), Fix128::ZERO),
        );
        // x cross impulse, at x = (1 + 1/128, _, 2) where the contact found the point
        assert_near(
            "angular impulse",
            fluid.body_angular_impulses()[0],
            Vec3Fix::new(over(2, 128), over(2, 256), over(-129, 128 * 128)),
        );
    }

    /// oracle (by hand): a coefficient above one is no less a coefficient. At 3/2 the point
    /// loses 3/2 g dt = 3/32, and the ground gets more along itself than it was pressed with
    #[test]
    fn a_coefficient_above_one_takes_more_than_the_push() {
        let steep = FrictionCoefficient::new(over(3, 2)).expect("not negative");
        assert_eq!(steep.value(), over(3, 2));
        let (lo, hi) = corners();
        let mut fluid = scene(Vec3Fix::from_int(1, 0, 2), along_x(Fix128::ONE))
            .with_sdf_body(ground(), lo, hi)
            .expect("no walls");
        assert!(fluid.set_body_friction(0, steep));
        fluid.step(over(1, 128)).expect("no walls");
        assert_near("velocity", fluid.velocities[0], along_x(over(29, 32)));
        let friction = fluid.body_friction_impulses()[0];
        assert_near("impulse", friction.impulse, along_x(over(3, 256)));
        assert_near("push", along_x(friction.push), along_x(over(1, 128)));
    }

    /// oracle (by hand): 1/64 m/s is less than the 1/32 friction may take, so the point stops
    /// where it began and the ground gets its whole `m v`, not the bound
    #[test]
    fn a_point_slower_than_the_bound_stops_and_does_not_turn_round() {
        let fluid = slid(over(1, 64));
        assert_near("velocity", fluid.velocities[0], Vec3Fix::ZERO);
        assert_near("position", fluid.positions[0], Vec3Fix::from_int(1, 0, 2));
        let friction = fluid.body_friction_impulses()[0];
        assert_near("impulse", friction.impulse, along_x(over(1, 512)));
        assert_near("push", along_x(friction.push), along_x(over(1, 128)));

        // at rest there is nothing to take, and the push is still reported
        let still = slid(Fix128::ZERO);
        assert_near("at rest", still.velocities[0], Vec3Fix::ZERO);
        let friction = still.body_friction_impulses()[0];
        assert_eq!(friction.impulse, Vec3Fix::ZERO);
        assert_near(
            "push at rest",
            along_x(friction.push),
            along_x(over(1, 128)),
        );
    }

    /// Ground in a body frame, moving along x at 1 m/s
    fn on_a_belt(start: Vec3Fix, velocity: Vec3Fix) -> Fluid {
        let (lo, hi) = corners();
        let mut fluid = scene(start, velocity)
            .with_body_in_frame(ground(), lo, hi)
            .expect("no walls, no pose");
        assert!(fluid.set_body_friction(0, half()));
        assert!(fluid.set_body_frame(
            0,
            BodyFrame {
                velocity: along_x(Fix128::ONE),
                ..BodyFrame::AT_ORIGIN
            },
        ));
        fluid.step(over(1, 128)).expect("no walls");
        fluid
    }

    /// oracle (by hand): the slip is against the moving surface, so a point at rest gains 1/32
    #[test]
    fn a_moving_solid_drags_a_point_at_rest_along() {
        let fluid = on_a_belt(Vec3Fix::from_int(1, 0, 2), Vec3Fix::ZERO);
        assert_near("velocity", fluid.velocities[0], along_x(over(1, 32)));
        assert_near(
            "impulse",
            fluid.body_friction_impulses()[0].impulse,
            along_x(over(-1, 256)),
        );
    }

    /// A centre inside a moving solid on its way out loses its outward velocity: the solid
    /// pulled it, and a pull bounds no friction. The 1/2 m/s against the surface stays.
    #[test]
    fn a_solid_that_pulls_gives_no_friction() {
        let start = Vec3Fix::new(Fix128::ONE, over(-1, 4), Fix128::from_int(2));
        let out = Vec3Fix::new(over(1, 2), Fix128::ONE, Fix128::ZERO);
        let fluid = on_a_belt(start, out);
        // the scene does what it claims: the solid took the way out, 1 - 1/16 m/s
        assert_near(
            "whole impulse",
            fluid.body_impulses()[0],
            Vec3Fix::new(Fix128::ZERO, over(15, 128), Fix128::ZERO),
        );
        assert_near("velocity", fluid.velocities[0], along_x(over(1, 2)));
        let friction = fluid.body_friction_impulses()[0];
        assert_eq!(friction.impulse, Vec3Fix::ZERO);
        assert_eq!(friction.push, Fix128::ZERO);
    }

    /// `particle_mass` is a public number and may be 0: such a point pushes no solid, so there
    /// is nothing to rub with and it keeps its speed. The ground still holds it.
    #[test]
    fn a_point_without_mass_is_held_but_not_rubbed() {
        let (lo, hi) = corners();
        let start = Vec3Fix::from_int(1, 0, 2);
        let config = FluidConfig {
            particle_mass: Fix128::ZERO,
            ..scene(start, Vec3Fix::ZERO).config
        };
        let mut fluid = Fluid::new(vec![start], config)
            .with_sdf_body(ground(), lo, hi)
            .expect("no walls");
        fluid.velocities[0] = along_x(Fix128::ONE);
        assert!(fluid.set_body_friction(0, half()));
        fluid.step(over(1, 128)).expect("no walls");
        assert_near("velocity", fluid.velocities[0], along_x(Fix128::ONE));
        assert_near(
            "position",
            fluid.positions[0],
            start + along_x(over(1, 128)),
        );
        assert_eq!(fluid.body_friction_impulses(), [BodyFriction::ZERO]);
        assert_eq!(fluid.body_impulses(), [Vec3Fix::ZERO]);
    }
}

/// Ground resistance of one substep by hand (contract: `GroundResistance::new`,
/// `Fluid::set_ground_resistance`, `Fluid::ground_resistance_impulses`, `Fluid::pieces`,
/// `Fluid::count_pieces`, MODEL "ground resistance at the solids"; the scenes over time are in
/// `tests/analytic_fluid_ground_resistance.rs`).
///
/// One substep of `dt` = 1/128 s, `g` = 8 m/s^2, `m` = 1/8 kg, level ground, `k` = 32 /s: the
/// ground carries the whole weight, so a piece loses the share `k dt` = 1/4 of its mean speed.
/// Every number is a binary fraction. The points are far from the box of the density map, so
/// the contact alone holds them, and no iteration moves them against each other.
#[cfg(all(test, feature = "std"))]
mod ground_resistance_tests {
    use super::*;
    use crate::fluid_boundary_map::BodyFrame;
    use crate::math::QuatFix;
    use crate::sdf_collider::{ClosureSdf, SdfCollider};

    fn q(n: i64, d: i64) -> Fix128 {
        Fix128::from_ratio(n, d)
    }

    fn at(x: Fix128, y: Fix128, z: Fix128) -> Vec3Fix {
        Vec3Fix::new(x, y, z)
    }

    fn along_x(x: Fix128) -> Vec3Fix {
        at(x, Fix128::ZERO, Fix128::ZERO)
    }

    fn rate(per_second: i64) -> GroundResistance {
        GroundResistance::new(Fix128::from_int(per_second)).expect("not negative")
    }

    /// Equal up to 16 units in the last place: a square root and a few divisions may round
    fn assert_near(what: &str, got: Vec3Fix, want: Vec3Fix) {
        let allowed = Fix128::from_raw(0, 16);
        let off = got - want;
        for part in [off.x, off.y, off.z] {
            assert!(
                part <= allowed && -part <= allowed,
                "{what}: {got:?}, expected {want:?}"
            );
        }
    }

    fn ground() -> SdfCollider {
        SdfCollider::new_static(
            Box::new(ClosureSdf::new(|_, y, _| y, |_, _, _| (0.0, 1.0, 0.0))),
            Vec3Fix::ZERO,
            QuatFix::IDENTITY,
        )
        .expect("a field without walls")
    }

    fn quiet() -> FluidConfig {
        FluidConfig {
            substeps: 1,
            iterations: 0,
            kernel_radius: q(1, 4),
            gravity: Vec3Fix::from_int(0, -8, 0),
            particle_mass: q(1, 8),
            viscosity: Fix128::ZERO,
            surface_tension: Fix128::ZERO,
            vorticity_strength: Fix128::ZERO,
            ..FluidConfig::default()
        }
    }

    fn corners() -> (Vec3Fix, Vec3Fix) {
        let c = q(1, 4);
        (at(-c, -c, -c), at(c, c, c))
    }

    /// `points` with their speeds along x, over ground of the rate `resistance`
    fn on_ground(
        points: &[(Vec3Fix, Fix128)],
        config: FluidConfig,
        resistance: GroundResistance,
    ) -> Fluid {
        let (lo, hi) = corners();
        let mut fluid = Fluid::new(points.iter().map(|p| p.0).collect(), config)
            .with_sdf_body(ground(), lo, hi)
            .expect("no walls");
        for (v, p) in fluid.velocities.iter_mut().zip(points) {
            *v = along_x(p.1);
        }
        assert!(fluid.set_ground_resistance(0, resistance));
        fluid
    }

    fn step(fluid: &mut Fluid) {
        fluid.step(q(1, 128)).expect("no walls");
    }

    #[test]
    fn a_negative_rate_is_refused_by_value_and_a_solid_keeps_its_own() {
        let negative = q(-1, 2);
        assert_eq!(
            GroundResistance::new(negative),
            Err(NegativeGroundResistance(negative))
        );
        assert_eq!(
            NegativeGroundResistance(negative).to_string(),
            "a ground resistance of -0.5 per second is negative"
        );
        assert_eq!(
            GroundResistance::new(Fix128::ZERO),
            Ok(GroundResistance::NONE)
        );
        assert_eq!(rate(32).value(), Fix128::from_int(32));

        let (lo, hi) = corners();
        let start = (Vec3Fix::from_int(1, 0, 2), Fix128::ONE);
        let mut fluid = on_ground(&[start], quiet(), GroundResistance::NONE)
            .with_sdf_body(ground(), lo, hi)
            .expect("no walls");
        assert!(!fluid.set_ground_resistance(2, rate(1)));
        assert!(fluid.set_ground_resistance(1, rate(7)));
        assert_eq!(fluid.ground_resistance(0), Some(GroundResistance::NONE));
        assert_eq!(fluid.ground_resistance(1), Some(rate(7)));
        assert_eq!(fluid.ground_resistance(2), None);
        assert!(fluid.ground_resistance_impulses().is_empty());
        step(&mut fluid);
        assert_eq!(fluid.ground_resistance_impulses().len(), 2);
        assert_eq!(fluid.ground_resistance_impulses()[0], GroundDrag::ZERO);
        // the value goes with its solid, the report of the last step does not outlive the list
        assert!(fluid.remove_body(0));
        assert_eq!(fluid.ground_resistance(0), Some(rate(7)));
        assert!(fluid.ground_resistance_impulses().is_empty());
    }

    /// oracle (by hand): 1 m/s becomes 3/4, the ground gets the lost `m v` = 1/32 and the fall
    /// `m g dt` = 1/128. The place has moved with the 1 m/s it had. The point in the air falls
    /// and loses nothing.
    #[test]
    fn a_sliding_point_loses_the_share_k_dt_and_the_ground_receives_it() {
        let start = Vec3Fix::from_int(1, 0, 2);
        let points = [
            (start, Fix128::ONE),
            (start + Vec3Fix::from_int(0, 1, 0), Fix128::ONE),
        ];
        let mut fluid = on_ground(&points, quiet(), rate(32));
        assert_eq!(fluid.pieces(), None);
        step(&mut fluid);
        assert_near("velocity", fluid.velocities[0], along_x(q(3, 4)));
        assert_near(
            "in the air",
            fluid.velocities[1],
            at(Fix128::ONE, q(-1, 16), Fix128::ZERO),
        );
        assert_near("place", fluid.positions[0], start + along_x(q(1, 128)));
        let drag = fluid.ground_resistance_impulses()[0];
        assert_near("impulse", drag.impulse, along_x(q(1, 32)));
        assert_near("time", along_x(drag.loaded_time), along_x(q(1, 128)));
        assert_near(
            "whole impulse",
            fluid.body_impulses()[0],
            at(q(1, 32), q(-1, 128), Fix128::ZERO),
        );
        // place cross impulse, at (129/128, 0, 2)
        assert_near(
            "angular impulse",
            fluid.body_angular_impulses()[0],
            at(q(2, 128), q(2, 32), q(-129, 128 * 128)),
        );
        // the change of the summed speeds: the held fall and the lost quarter
        assert_near(
            "stage",
            fluid.step_momentum().contacts,
            at(q(-1, 4), q(1, 16), Fix128::ZERO),
        );
        assert_eq!((fluid.pieces(), fluid.count_pieces()), (Some(2), 2));
    }

    /// oracle (by hand): two points 1/8 m apart with 1 and 0 m/s are one piece of 1/2 m/s. Both
    /// lose 1/8 m/s, so the slower one is pushed back; a law for each point alone would leave
    /// 3/4 and 0. A third point 1 m away with 1/2 m/s loses its own quarter, 1/8 m/s
    #[test]
    fn a_piece_loses_the_share_of_its_mean_speed_every_particle_the_same() {
        let start = Vec3Fix::from_int(1, 0, 2);
        let points = [
            (start, Fix128::ONE),
            (start + along_x(q(1, 8)), Fix128::ZERO),
            (start + along_x(Fix128::ONE), q(1, 2)),
        ];
        let mut fluid = on_ground(&points, quiet(), rate(32));
        step(&mut fluid);
        for (v, want) in fluid.velocities.iter().zip([q(7, 8), q(-1, 8), q(3, 8)]) {
            assert_near("velocity", *v, along_x(want));
        }
        assert_eq!((fluid.pieces(), fluid.count_pieces()), (Some(2), 2));
        let drag = fluid.ground_resistance_impulses()[0];
        assert_near("impulse", drag.impulse, along_x(q(3, 64)));
        assert_near("time", along_x(drag.loaded_time), along_x(q(1, 128)));
    }

    /// oracle (by hand): the slip is against the moving surface, so a point at rest on ground of
    /// 1 m/s gains 1/4 m/s
    #[test]
    fn a_moving_solid_takes_a_point_at_rest_along() {
        let (lo, hi) = corners();
        let mut fluid = Fluid::new(vec![Vec3Fix::from_int(1, 0, 2)], quiet())
            .with_body_in_frame(ground(), lo, hi)
            .expect("no walls, no pose");
        assert!(fluid.set_ground_resistance(0, rate(32)));
        assert!(fluid.set_body_frame(
            0,
            BodyFrame {
                velocity: along_x(Fix128::ONE),
                ..BodyFrame::AT_ORIGIN
            },
        ));
        step(&mut fluid);
        assert_near("velocity", fluid.velocities[0], along_x(q(1, 4)));
        let drag = fluid.ground_resistance_impulses()[0];
        assert_near("impulse", drag.impulse, along_x(q(-1, 32)));
    }

    /// The share is `min(1, k dt load)`: a point with `k dt` = 2 stops and does not turn round,
    /// also with a rate whose product with the step leaves the number range
    #[test]
    fn a_share_ends_at_one() {
        let dt = q(1, 128);
        assert_eq!(rate(32).share(dt, Fix128::ONE), q(1, 4));
        assert_eq!(rate(32).share(dt, q(1, 2)), q(1, 8));
        assert_eq!(rate(128).share(dt, Fix128::ONE), Fix128::ONE);
        assert_eq!(rate(256).share(dt, Fix128::ONE), Fix128::ONE);
        assert_eq!(rate(i64::MAX).share(q(4, 1), Fix128::ONE), Fix128::ONE);
        assert_eq!(GroundResistance::NONE.share(dt, Fix128::ONE), Fix128::ZERO);

        let start = (Vec3Fix::from_int(1, 0, 2), Fix128::ONE);
        let mut fluid = on_ground(&[start], quiet(), rate(256));
        step(&mut fluid);
        assert_near("velocity", fluid.velocities[0], Vec3Fix::ZERO);
        let drag = fluid.ground_resistance_impulses()[0];
        assert_near("impulse", drag.impulse, along_x(q(1, 8)));
    }

    /// Nothing pushes a point in the air, and one without mass or without gravity has no weight
    /// to be carried: each keeps its speed along the ground, and no impulse is reported
    #[test]
    fn without_a_push_or_a_weight_nothing_is_taken() {
        let start = Vec3Fix::from_int(1, 0, 2);
        let high = start + Vec3Fix::from_int(0, 1, 0);
        let mut fluid = on_ground(&[(high, Fix128::ONE)], quiet(), rate(32));
        step(&mut fluid);
        assert_eq!(fluid.velocities[0].x, Fix128::ONE);
        // nothing was carried, so nothing was counted
        assert_eq!(fluid.pieces(), None);
        assert_eq!(fluid.ground_resistance_impulses(), [GroundDrag::ZERO]);

        let massless = FluidConfig {
            particle_mass: Fix128::ZERO,
            ..quiet()
        };
        let weightless = FluidConfig {
            gravity: Vec3Fix::ZERO,
            ..quiet()
        };
        for (config, counted) in [(massless, None), (weightless, Some(1))] {
            let mut fluid = on_ground(&[(start, Fix128::ONE)], config, rate(32));
            // falling onto the ground: with a mass that is a push, without gravity too
            fluid.velocities[0].y = -Fix128::ONE;
            step(&mut fluid);
            assert_near("velocity", fluid.velocities[0], along_x(Fix128::ONE));
            assert_eq!(fluid.pieces(), counted);
            assert_eq!(fluid.ground_resistance_impulses(), [GroundDrag::ZERO]);
        }
    }

    /// oracle (3, 4, 5): a push of (3, 4, 0) N is 5 N along (3/5, 4/5, 0), half a weight of 10 N
    #[test]
    fn the_load_is_the_length_of_the_push_beside_the_weight() {
        let push = Vec3Fix::from_int(3, 4, 0);
        let along = at(q(3, 5), q(4, 5), Fix128::ZERO);
        let ten = Some(Fix128::from_int(10));
        let (normal, load) = carried_share(push, ten).expect("a push and a weight");
        assert_near("direction", normal, along);
        assert_near("load", along_x(load), along_x(q(1, 2)));
        // the length counts and not its largest part: 5 N carry a weight of 9/2 N whole
        let (_, load) = carried_share(push, Some(q(9, 2))).expect("a push and a weight");
        assert_eq!(load, Fix128::ONE);
        // more than the weight carries it once
        let (normal, load) = carried_share(push, Some(Fix128::ONE)).expect("a push and a weight");
        assert_near("direction", normal, along);
        assert_eq!(load, Fix128::ONE);

        assert_eq!(carried_share(Vec3Fix::ZERO, ten), None);
        assert_eq!(carried_share(push, Some(Fix128::ZERO)), None);
        // a weight beyond the number range
        assert_eq!(carried_share(push, None), None);
    }

    /// Kernel radius 1/4 m, all distances exact
    #[test]
    fn pieces_are_counted_by_the_distance_of_pairs_and_across_a_periodic_face() {
        let count = |config: FluidConfig, points: &[Vec3Fix]| {
            Fluid::new(points.to_vec(), config).count_pieces()
        };
        let x = |n: i64| along_x(q(n, 16));
        assert_eq!(count(quiet(), &[]), 0);
        // 3/16 apart each: the ends are 6/16 apart and joined through the middle one, whatever
        // the order. The fourth is the radius itself away from the third, and is not
        assert_eq!(count(quiet(), &[x(0), x(6), x(3)]), 1);
        assert_eq!(count(quiet(), &[x(0), x(6), x(3), x(10)]), 2);
        // 3/16 along two axes is more than 4/16 in all
        let corner = at(q(3, 16), q(3, 16), Fix128::ZERO);
        assert_eq!(count(quiet(), &[Vec3Fix::ZERO, corner]), 2);

        // 1/16 and 15/16 are 2/16 apart across the face of a range from 0 to 1
        let around = FluidConfig {
            periodic: [
                PeriodicAxis::new(Fix128::ZERO, Fix128::ONE),
                None,
                PeriodicAxis::new(Fix128::ZERO, Fix128::ONE),
            ],
            ..quiet()
        };
        assert_eq!(count(quiet(), &[x(1), x(15)]), 2);
        assert_eq!(count(around, &[x(1), x(15)]), 1);
        assert_eq!(count(around, &[x(4), x(12)]), 2);
        // across the edge where both ranges end: 2/16 along each axis
        let (low, high) = (q(1, 16), q(15, 16));
        let ends = [at(low, Fix128::ZERO, low), at(high, Fix128::ZERO, high)];
        assert_eq!(count(around, &ends), 1);
        assert_eq!(count(quiet(), &ends), 2);

        let no_radius = FluidConfig {
            kernel_radius: Fix128::ZERO,
            ..quiet()
        };
        assert_eq!(count(no_radius, &[x(0), x(0)]), 2);
    }
}

/// The damping rate and the refusal of a step of no length (contract: `DampingRate::new`,
/// `DampingRate::kept_over`, `step` and `step_with_sdf`'s # Errors, MODEL "frame damping").
/// Scene: two particles 5 kernel radii apart with no gravity and no solid, so the damping
/// is the only stage that changes a velocity.
#[cfg(all(test, feature = "std"))]
#[allow(
    clippy::disallowed_methods,
    reason = "analytic reference: f64 closed form exp(-k t), independent of the Fix128 exp it checks"
)]
mod damping_rate_tests {
    use super::*;

    /// One unit in the last place of `Fix128`
    const ULP: f64 = 1.0 / 18_446_744_073_709_551_616.0;

    fn pair(rate: DampingRate) -> Fluid {
        let config = FluidConfig {
            gravity: Vec3Fix::ZERO,
            damping_rate: rate,
            ..FluidConfig::default()
        };
        let mut fluid = Fluid::new(vec![Vec3Fix::from_int(1, 0, 0), Vec3Fix::ZERO], config);
        fluid.velocities[0] = Vec3Fix::new(Fix128::from_ratio(1, 8), Fix128::ZERO, Fix128::ZERO);
        fluid.velocities[1] = Vec3Fix::new(Fix128::from_ratio(-3, 8), Fix128::ZERO, Fix128::ZERO);
        fluid
    }

    #[test]
    fn a_negative_rate_is_refused_and_zero_is_none() {
        let rate = Fix128::from_ratio(-1, 2);
        assert_eq!(DampingRate::new(rate), Err(NegativeDampingRate(rate)));
        assert_eq!(
            NegativeDampingRate(rate).to_string(),
            "a damping rate of -0.5 per second is negative"
        );
        assert_eq!(DampingRate::new(Fix128::ZERO), Ok(DampingRate::NONE));
        let two = DampingRate::new(Fix128::from_int(2)).expect("positive");
        assert_eq!(two.per_second(), Fix128::from_int(2));
        assert_eq!(DampingRate::NONE.kept_over(Fix128::ONE), Fix128::ONE);
    }

    /// oracle (closed form): one second of 60 steps keeps `exp(-k)` of a free velocity.
    /// Bound as in `tests/analytic_fluid_damping_rate.rs`: per step two roundings of the
    /// velocity recomputed from the moved position (`(2 * 60 + 1)` ulp for 2 substeps at
    /// 60 Hz) and a factor off by `(k + 2)` ulp relative, plus 4 f64 epsilons.
    #[test]
    fn a_free_velocity_decays_as_exp_of_minus_k_t() {
        let k = 2.0_f64;
        let mut fluid = pair(DampingRate::new(Fix128::from_int(2)).expect("positive"));
        for _ in 0..60 {
            fluid.step(Fix128::from_ratio(1, 60)).expect("no solid");
        }
        let substeps = fluid.config.substeps as f64;
        for (i, v0) in [0.125_f64, -0.375].into_iter().enumerate() {
            let got = fluid.velocities[i].x.to_f64();
            let want = v0 * (-k).exp();
            let recomputed = substeps * ULP * (60.0 * substeps + 1.0);
            let bound =
                60.0 * (recomputed + (k + 2.0) * v0.abs() * ULP) + 4.0 * f64::EPSILON * v0.abs();
            assert!(
                (got - want).abs() <= bound,
                "particle {i}: {got} vs {want} (bound {bound:e})"
            );
        }
        assert_ne!(
            fluid.step_momentum().damping,
            Vec3Fix::ZERO,
            "the damping stage is recorded"
        );
    }

    #[test]
    fn a_step_of_no_or_negative_length_is_refused_with_nothing_written() {
        let mut fluid = pair(DampingRate::new(Fix128::ONE).expect("positive"));
        let (x, v) = (fluid.positions.clone(), fluid.velocities.clone());
        for dt in [Fix128::ZERO, Fix128::from_ratio(-1, 60)] {
            assert_eq!(fluid.step(dt), Err(FluidStepRefusal::NonPositiveDt(dt)));
            assert_eq!(
                fluid.step_with_sdf(dt, &[]),
                Err(FluidSdfStepRefusal::NonPositiveDt(dt))
            );
            assert!(FluidStepRefusal::NonPositiveDt(dt)
                .to_string()
                .ends_with("is not positive"));
        }
        assert_eq!(fluid.positions, x);
        assert_eq!(fluid.velocities, v);
    }
}

#[cfg(test)]
mod tank_tests {
    //! The tank wall ([`Tank`], [`Fluid::with_tank`], [`Fluid::escaped`] and the hold after
    //! a stage), with expected values from the box's closed form: inside or on a face
    //! nothing moves, outside the move is the per-axis excess, the top is open. `Fix128`
    //! has no NaN, so the error side is the face itself and one ulp past it.
    use super::*;

    fn r(n: i64, d: i64) -> Fix128 {
        Fix128::from_ratio(n, d)
    }

    /// the smallest positive `Fix128` (one ulp)
    const ULP: Fix128 = Fix128::from_raw(0, 1);

    fn unit_tank() -> Tank {
        Tank::new(Vec3Fix::ZERO, Vec3Fix::from_int(1, 1, 1)).expect("every side is 1")
    }

    #[test]
    fn a_tank_needs_every_side_positive_and_keeps_its_corners() {
        let one = Vec3Fix::from_int(1, 1, 1);
        for max in [
            Vec3Fix::new(Fix128::ZERO, Fix128::ONE, Fix128::ONE),
            Vec3Fix::new(Fix128::ONE, Fix128::ZERO, Fix128::ONE),
            Vec3Fix::new(Fix128::ONE, Fix128::ONE, Fix128::ZERO),
            Vec3Fix::new(Fix128::ONE, -Fix128::ONE, Fix128::ONE),
        ] {
            assert_eq!(Tank::new(Vec3Fix::ZERO, max), None, "{max:?}");
        }
        let t = Tank::new(Vec3Fix::ZERO, one).expect("a unit box");
        assert_eq!((t.lower(), t.upper()), (Vec3Fix::ZERO, one));
        let tiny = Vec3Fix::new(ULP, ULP, ULP);
        assert!(
            Tank::new(Vec3Fix::ZERO, tiny).is_some(),
            "one ulp is a positive side"
        );
    }

    #[test]
    fn a_point_inside_or_on_a_face_stays_and_one_ulp_past_a_face_comes_back_by_that_ulp() {
        let t = unit_tank();
        let h = r(1, 2);
        // inside, on each closed face, on a corner: no move, not outside
        for p in [
            Vec3Fix::new(h, h, h),
            Vec3Fix::new(Fix128::ZERO, h, h),
            Vec3Fix::new(Fix128::ONE, h, h),
            Vec3Fix::new(h, Fix128::ZERO, h),
            Vec3Fix::new(h, h, Fix128::ZERO),
            Vec3Fix::new(h, h, Fix128::ONE),
            Vec3Fix::ZERO,
        ] {
            assert_eq!(t.push_back(p), Vec3Fix::ZERO, "{p:?}");
            assert!(!t.outside(p), "{p:?}");
        }
        // one ulp past each closed face: outside, and the move is that ulp inward
        let cases = [
            (
                Vec3Fix::new(-ULP, h, h),
                Vec3Fix::new(ULP, Fix128::ZERO, Fix128::ZERO),
            ),
            (
                Vec3Fix::new(Fix128::ONE + ULP, h, h),
                Vec3Fix::new(-ULP, Fix128::ZERO, Fix128::ZERO),
            ),
            (
                Vec3Fix::new(h, -ULP, h),
                Vec3Fix::new(Fix128::ZERO, ULP, Fix128::ZERO),
            ),
            (
                Vec3Fix::new(h, h, -ULP),
                Vec3Fix::new(Fix128::ZERO, Fix128::ZERO, ULP),
            ),
            (
                Vec3Fix::new(h, h, Fix128::ONE + ULP),
                Vec3Fix::new(Fix128::ZERO, Fix128::ZERO, -ULP),
            ),
        ];
        for (p, back) in cases {
            assert!(t.outside(p), "{p:?}");
            assert_eq!(t.push_back(p), back, "{p:?}");
            assert!(!t.outside(p + back), "{p:?} lands on the face");
        }
        // the top is open: far above the rim is not outside and does not move
        let above = Vec3Fix::new(h, Fix128::from_int(1000), h);
        assert!(!t.outside(above));
        assert_eq!(t.push_back(above), Vec3Fix::ZERO);
        // past a corner on two axes: the closest point is the per-axis excess
        let p = Vec3Fix::new(r(-3, 2), r(-1, 4), r(9, 4));
        assert_eq!(t.push_back(p), Vec3Fix::new(r(3, 2), r(1, 4), r(-5, 4)));
        assert_eq!(
            p + t.push_back(p),
            Vec3Fix::new(Fix128::ZERO, Fix128::ZERO, Fix128::ONE)
        );
    }

    #[test]
    fn with_tank_is_refused_for_a_flat_box_and_escaped_counts_the_centres_outside() {
        let pos = vec![Vec3Fix::new(r(1, 2), r(1, 2), r(1, 2))];
        let plain = Fluid::new(pos.clone(), FluidConfig::default());
        assert_eq!(plain.tank(), None);
        let flat = Vec3Fix::new(Fix128::ONE, Fix128::ZERO, Fix128::ONE);
        assert!(Fluid::new(pos.clone(), FluidConfig::default())
            .with_tank(Vec3Fix::ZERO, flat)
            .is_none());
        let mut fluid = plain
            .with_tank(Vec3Fix::ZERO, Vec3Fix::from_int(1, 1, 1))
            .expect("a unit box");
        assert_eq!(fluid.tank(), Some(unit_tank()));
        assert_eq!(fluid.escaped(), 0);
        // written outside through the public positions: one ulp past the floor, far past
        // a side, and above the open top (not outside)
        fluid.positions = vec![
            Vec3Fix::new(r(1, 2), -ULP, r(1, 2)),
            Vec3Fix::new(Fix128::from_int(7), r(1, 2), r(1, 2)),
            Vec3Fix::new(r(1, 2), Fix128::from_int(7), r(1, 2)),
            Vec3Fix::new(Fix128::ONE, Fix128::ZERO, Fix128::ZERO),
        ];
        assert_eq!(fluid.escaped(), 2);
        // without a tank nothing is outside
        let mut open = Fluid::new(pos, FluidConfig::default());
        open.positions[0] = Vec3Fix::from_int(-7, -7, -7);
        assert_eq!(open.escaped(), 0);
    }

    #[test]
    fn holding_puts_a_centre_on_the_face_and_keeps_only_the_inward_velocity() {
        let cfg = FluidConfig::default();
        let m = cfg.particle_mass;
        let mut fluid = Fluid::new(vec![Vec3Fix::ZERO; 2], cfg)
            .with_tank(Vec3Fix::ZERO, Vec3Fix::from_int(1, 1, 1))
            .expect("a unit box");
        let h = r(1, 2);
        // centre 0 below the floor moving down and sideways; centre 1 inside moving out
        fluid.positions = vec![Vec3Fix::new(h, r(-1, 4), h), Vec3Fix::new(h, h, h)];
        fluid.velocities = vec![Vec3Fix::from_int(3, -5, 2), Vec3Fix::from_int(0, -9, 0)];
        fluid.hold_in_tank();
        assert_eq!(fluid.positions[0], Vec3Fix::new(h, Fix128::ZERO, h));
        assert_eq!(fluid.predicted[0], fluid.positions[0]);
        // the outward (downward) component is removed, the tangential ones kept
        assert_eq!(fluid.velocities[0], Vec3Fix::from_int(3, 0, 2));
        // inside: untouched
        assert_eq!(fluid.positions[1], Vec3Fix::new(h, h, h));
        assert_eq!(fluid.velocities[1], Vec3Fix::from_int(0, -9, 0));
        // the wall's impulse is the momentum it removed: (0, +5, 0) m
        assert_eq!(fluid.wall_impulse(), Vec3Fix::from_int(0, 5, 0) * m);
        assert_eq!(fluid.escaped(), 0);
        // below the floor but moving inward: the inward velocity is kept
        fluid.positions[0] = Vec3Fix::new(h, -ULP, h);
        fluid.velocities[0] = Vec3Fix::from_int(0, 4, 0);
        fluid.hold_in_tank();
        assert_eq!(fluid.positions[0], Vec3Fix::new(h, Fix128::ZERO, h));
        assert_eq!(fluid.velocities[0], Vec3Fix::from_int(0, 4, 0));
    }

    #[test]
    fn a_step_leaves_a_centre_moving_through_the_floor_on_it_and_the_open_top_free() {
        // no gravity, two centres 1/2 apart (more than h = 1/5, so no pair): centre 0 moves
        // down by 1 in the step (from y = 1/2 it would end at -1/2), centre 1 up by 1
        let cfg = FluidConfig {
            gravity: Vec3Fix::ZERO,
            ..FluidConfig::default()
        };
        let q = r(1, 4);
        let h = r(1, 2);
        let mut fluid = Fluid::new(
            vec![Vec3Fix::new(q, h, h), Vec3Fix::new(r(3, 4), h, h)],
            cfg,
        )
        .with_tank(Vec3Fix::ZERO, Vec3Fix::from_int(1, 1, 1))
        .expect("a unit box");
        fluid.velocities = vec![Vec3Fix::from_int(0, -60, 0), Vec3Fix::from_int(0, 60, 0)];
        fluid.step(r(1, 60)).expect("a positive dt and no solids");
        // the floor holds centre 0 on it; x and z do not move
        assert_eq!(fluid.positions[0], Vec3Fix::new(q, Fix128::ZERO, h));
        // the open top lets centre 1 rise past the rim
        assert!(
            fluid.positions[1].y > Fix128::ONE,
            "{:?}",
            fluid.positions[1]
        );
        assert_eq!(fluid.escaped(), 0);
        // without the tank the same step leaves centre 0 below the floor
        let mut free = Fluid::new(
            vec![Vec3Fix::new(q, h, h), Vec3Fix::new(r(3, 4), h, h)],
            cfg,
        );
        free.velocities = vec![Vec3Fix::from_int(0, -60, 0), Vec3Fix::from_int(0, 60, 0)];
        free.step(r(1, 60)).expect("a positive dt and no solids");
        assert!(
            free.positions[0].y < Fix128::ZERO,
            "{:?}",
            free.positions[0]
        );
    }

    #[test]
    fn the_wall_inside_the_solver_loop_sets_the_step_velocity_from_the_floor() {
        // one centre has no neighbour, so the density correction is zero (the pair sum is
        // empty and a centre's own kernel gradient is zero): the only move of `predicted`
        // inside the loop is the tank wall's
        let cfg = FluidConfig {
            substeps: 1,
            gravity: Vec3Fix::ZERO,
            viscosity: Fix128::ZERO,
            vorticity_strength: Fix128::ZERO,
            surface_tension: Fix128::ZERO,
            particle_mass: Fix128::from_int(2),
            ..FluidConfig::default()
        };
        let q = r(1, 4);
        let h = r(1, 2);
        let mut fluid = Fluid::new(vec![Vec3Fix::new(q, q, h)], cfg)
            .with_tank(Vec3Fix::ZERO, Vec3Fix::from_int(1, 1, 1))
            .expect("a unit box");
        fluid.velocities = vec![Vec3Fix::from_int(0, -64, 0)];
        // dt = 1/64: the prediction is y = 1/4 - 1 = -3/4, put back on the floor (3/4 up)
        // inside the loop, so v = (0 - 1/4) / dt = -16 = -p0.y / dt, and the wall's impulse
        // is back * m / dt^2 * dt = 3/4 * 2 * 64 = 96 = m * (v_y - v0_y) = 2 * (-16 + 64)
        assert_eq!(fluid.step(r(1, 64)), Ok(()));
        assert_eq!(fluid.positions[0], Vec3Fix::new(q, Fix128::ZERO, h));
        assert_eq!(fluid.velocities[0], Vec3Fix::from_int(0, -16, 0));
        assert_eq!(fluid.wall_impulse(), Vec3Fix::from_int(0, 96, 0));
        assert_eq!(fluid.escaped(), 0);
    }
}

#[cfg(test)]
#[path = "../tests/lib/fluid_edge_oracles.rs"]
mod edge_oracles;
