//! Thick chain: a planar chain of links, each of a fixed area, moving between walls given as
//! a signed distance field. A stretched link is thinner, a link held between walls is longer:
//! a soft body that cannot tear, squeezed through a passage narrower than itself.
//!
//! # MODEL
//!
//! - **Equations.** Particles `x_i` (inverse mass `w_i`) joined by links `k = (i, i + 1)` of
//!   rest length `l0_k` and area `A_k = 2 r0 l0_k` (a strip of half-width `r0` at rest). A
//!   link of length `l` has the radius `r = max(A / (2 l), r_min)` ([`ThickChain::radius`]).
//!   A substep `h` (position based dynamics with compliance, Macklin et al. 2016, "XPBD"):
//!   `v ← v max(0, 1 − k h) + h (g + a_i)`, `x ← x + h v`; then per iteration, for each link
//!   the stretch constraint `C` with compliance `α`, its multiplier accumulated over the
//!   substep's iterations, `Δλ = (−C − (α / h²) λ) / ((w_i + w_j) |∇C|² + α / h²)`,
//!   `Δx = w ∇C Δλ` (so the tension `T = C |∇C| / α` does not depend on the number of
//!   iterations). With a retardation time `τ` (Kelvin-Voigt: a viscous stress `τ` times the
//!   rate of the elastic one) the same solve carries `γ = τ / h`:
//!   `Δλ = (−C − (α / h²) λ − γ ∇C·(x − x_start)) / ((1 + γ)(w_i + w_j) |∇C|² + α / h²)`,
//!   so a mode of frequency `ω` under the drag `k` goes by
//!   `e₊ (1 + ω² h² + τ ω² h) = e (1 + τ ω² h) + (1 − k h)(e − e₋)` a substep: it loses
//!   `k + τ ω²` of its rate, the fast modes first. The law of the stretch ([`ThickChainStretch`]) is either linear, `C = l − l0`
//!   with `α` given, `T = (l − l0) / α`; or the incompressible neo-Hookean solid in plane
//!   strain: with `λ = l / l0` its energy per rest area is `W = (μ / 2)(λ² + λ⁻² − 2) =
//!   (μ / 2)(λ − 1/λ)²` (`μ` the shear modulus; the width follows as `1/λ`), so `C = λ − 1/λ`
//!   and `α = 1 / (μ A)` exactly, `T = μ w0 (λ − λ⁻³)` with `w0 = 2 r0` the rest width
//!   (`4 μ w0 (λ − 1)` at small stretch, the plane strain modulus; without bound as `λ → 0`);
//!   and for each sample `p = (1 − t) x_i + t x_j` of each link (samples at most `r_min / 2`
//!   apart, the ends included) the wall constraint `C = d(p) − r ≥ 0`, `d` the distance to
//!   the wall: a disc of the link's radius fits at every sample. It is one-sided and rigid,
//!   `Δλ = −C / (w_i |∇_i C|² + w_j |∇_j C|²)` when `C < 0`, with the whole gradient:
//!   `∇_i C = (1 − t) G − (r / l) u`, `∇_j C = t G + (r / l) u`, `u` the link's direction, `G`
//!   the wall's slope as the central difference of `d` over `±r_min / 8` (the normal at a
//!   single wall, zero midway between two parallel walls), the `r / l` term absent at
//!   `r = r_min`. So a sample is moved off the wall and its link made longer and thinner in
//!   the proportion of the gradients; between two walls only the second is left, and the link
//!   settles at `l = A / (2 c)` in a channel of half-width `c`. The walls press on the link
//!   with the sum of the multipliers: in that channel `T l / c` for both walls together,
//!   `T` the link's tension ([`ThickChain::wall_force`]). Then `v ← (x − x_start) / h`, and friction (Coulomb, per link): the
//!   velocity of the link's centre of mass across the walls' mean slope `Σ Δλ G / Σ Δλ` drops
//!   by at most `μ Σ Δλ / (h (m_i + m_j))`, both ends alike; the lengthening itself meets no
//!   friction.
//!   The conforming rule ([`ThickChainFit::Conforming`], neo-Hookean links) lets a link take
//!   the shape of the space it has. Its samples' shares `ω_j` (trapezoid weights that add up
//!   to 1) are each as long as the wall there makes them, `μ_j = r_rest / d_j` (a planar
//!   share keeps its area, width times length; not the `λ^(−1/2)` of a rod in space), or as
//!   the link's tension does, `λ*`, whichever is more: `l / l0 = Σ ω_j max(λ*, μ_j)`. The
//!   link's energy is `A Σ ω_j W(max(λ*, μ_j))` and its tension `T(λ*)`: one constraint
//!   `C = √(Σ ω_j (m_j − 1/m_j)²)` (`m_j` the larger of `λ*` and `μ_j`) with the compliance
//!   `1 / (μ A)` and one multiplier, whichever shares are held. Its slope moves the ends
//!   along the link with the tension and each held share's sample along the wall's slope
//!   with what the share carries above the tension, `∝ (m̃_j s_j − m̃* s*) r_rest / d_j²`
//!   (`m̃ = m − 1/m`, `s = 1 + m⁻²`): the gel's own press on the walls, and what throws a
//!   squeezed body out of an open end. A link cannot be shorter than `l0 Σ ω_j μ_j`: the
//!   hard wall (its radius at most the harmonic mean of the distances). At that length `λ*`
//!   is the least `μ_j` (its limit from above), so the tension has no jump there: the link
//!   pulls, the hard wall answers, and that push is the walls' force, `T l / c` in a
//!   channel as under the disc rule. The samples of a link are laid out once, for the
//!   longest it may be (`l0 reach`, `ceil(2 l0 reach / r_min) + 1` spans): their number does
//!   not follow the link's length, so the energy has no jump as the link stretches; a link
//!   beyond `l0 reach` is refused. A pass takes every link's energy step, then the hard
//!   walls of all links at once, then keeps each middle line `r_min` off the walls. The hard
//!   walls are solved together because links side by side share a particle: a push on one
//!   changes its neighbours' lengths. With each condition made linear where the links are,
//!   the pushes `p` satisfy `p ≥ 0`, no link left short, and a push only on a link exactly
//!   at its walls' length; the links on their walls form runs, each run one tridiagonal
//!   system solved directly, a link whose push would pull taken off and a link the others
//!   would leave short put on, at most 8 rounds in the links' order. A pass whose rounds end
//!   unsettled is counted ([`ThickChain::walls_unsettled`]). Solved one link after another
//!   instead, a run of held links rests short of its walls' length by a part that goes with
//!   the substep squared (measured: up to 4.6e-4 of `l0` at 1/960 s, a quarter of that at
//!   half the substep), and the stated energy is then not the state's.
//!   What is left under the conforming rule is a term of the time step: in a pass every
//!   link takes its energy step in the links' order before the walls are solved; a link's
//!   own step shortens it and its two neighbours' steps lengthen it back, equally to first
//!   order in `(ω h)²`, and beside an end link (half the mass at its end, and first in the
//!   order) a second-order part of one sign remains, so that link rests a little longer
//!   than its walls ask and the walls' force is short by a part of `(ω h)²` (measured, six
//!   links of 10 mm held from 100 to 54 mm wide: the excess length 8.6e-6, 3.0e-7 and 5.4e-9
//!   of the length and the force 0.9919, 0.9978 and 0.9994 of `T l / c` at 8, 16 and 32
//!   substeps of 1/60 s; more passes do not change it).
//!   Bending ([`ThickChain::bending`], [`ThickChainBend::Section`]; a chain is made
//!   without it, and then a joint turns freely). A link stretched to `λ` at the middle of
//!   its width and bent to the curvature `κ` is Rivlin's flexure of an incompressible
//!   neo-Hookean block in plane strain (1949: a fibre at `y` from the middle has the stretch
//!   `λ (1 − κ y)` and the length `l (1 − κ y)`): its energy is
//!   `(μ A / 2) [λ² (1 + a²) + λ⁻² artanh(a) / a − 2]`, `a = κ r`, `r = r0 / λ`. At `a = 0`
//!   that is the stretch energy above; the rest, `(μ A / 2) κ² r0² [1 + λ⁻⁴ g(a)]` with
//!   `g(a) = (artanh(a) / a − 1) / a²`, is the bending: `(B / 2) κ² l` at rest and for small
//!   `κ`, `B = (8/3) μ r0³` (the plane strain modulus `4 μ` times `(2 r0)³ / 12`), and
//!   without bound as `a → 1`, as `½ ln(2 / (1 − a))`: a link cannot be bent to the radius
//!   of its half-width, where its inner side would have no length. The joint at particle
//!   `i` has the curvature `κ = 2 tan(θ / 2) / l̄` (`θ` the angle its two links turn by,
//!   `tan(θ / 2)` from their cross and dot products; `l̄` the mean of their lengths), and
//!   each of the two links gives the joint half of its bending energy at that curvature,
//!   with its own `λ` and `r`: the joint's energy is `(μ / 2) C²`, `C = κ S`,
//!   `S² = Σ (A / 2) r0² (1 + λ⁻⁴ g(κ r0 / λ))` over the two links, a constraint of
//!   compliance `1 / μ` solved as a link's stretch is (the Kelvin-Voigt term on it too),
//!   after the stretches in each pass. `C` has the sign of the turn and no corner at a
//!   straight joint. Its slope has every term: the angle's, and the lengths' through `l̄`,
//!   `λ` and `a` (a bent link is pulled longer and thinner by its bending). `g` is summed
//!   as `Σ a²ⁿ / (2n + 3)` to 18 terms with `a² < 1/16` (what is left out is below `2⁻⁸¹`;
//!   there the closed form cancels) and taken from [`Fix128::ln`] from there on; the two
//!   are within `2⁻⁵⁰` of each other where one hands over. A joint with `a ≥ 1 − 2⁻²⁰` for
//!   either of its links, or folded flat, is [`ThickChainError::Folded`]: refused when the
//!   law is set, and in a step when the chain is there at the start of a pass, after the
//!   substep has been halved as often as the setting allows
//!   ([`ThickChain::substep_retries`] counts the substeps taken again in halves).
//!   With the law the constraints of a substep are solved another way: all the particles
//!   together, as steps down the substep's potential. With `x̃` the particles after the
//!   velocity step (and on by what the walls push them in each pass) the substep is the
//!   minimum of `Ψ(x) = Σ m |x − x̃|² / 2 + Σ [C² + γ (C − C_start)²] h² / (2 α)` over the
//!   links' stretches and the joints (`C_start` a constraint's value where the substep
//!   started): its stationary point is the backward Euler step of the energy itself with
//!   the Kelvin-Voigt stress `γ (C − C_start) / α`, and at rest the energy's stationary
//!   point whatever the substep. (The Kelvin-Voigt term of a link without the law is
//!   `γ ∇C · (x − x_start)`, the same to the first order of the substep's move; in this
//!   form the step has a potential, and a part of a step can be judged by it.) A pass
//!   takes the step `d` of `[M / h² + (1 + γ) Gᵀ diag(1 / α) G] d = −∇Ψ / h²` (`G` the
//!   constraints' slopes, `M` the masses): the second slopes of `Ψ` without those of the
//!   constraints (Gauss-Newton), positive definite whatever the state. In the coordinates'
//!   order along the chain the system has no entry further than 5 from its diagonal (a
//!   joint ties a particle to the next but one); it is factored as `L D Lᵀ` in that order,
//!   without a square root, the same operations whatever the state. Then the pass moves
//!   the chain by the first of `d`, `d / 2`, `d / 4`, `d / 8` and `d / 16` that lowers `Ψ`
//!   by a ten-thousandth of what its slope along `d` promises for that part (Armijo's
//!   rule; all five are worked out whichever is taken, a part that would bend a joint past
//!   the radius of a link's half-width lowers nothing; the search ends at the part taken,
//!   and the parts after it would not change the choice). Where none does, or where the
//!   whole step's promise is itself below what `Ψ / h²` resolves, and the step does not
//!   point up `Ψ`, the first that does to that resolution is taken: a
//!   joint's constraint is built from products of two links' offsets, which the arithmetic
//!   holds to one unit of `2⁻⁶⁴` whatever their size, and from the root of a sum of the
//!   order of `r0⁴`, so `C` is held to about `2 |κ| / S` such units and a constraint's
//!   energy to its stiffness times `|C| + γ |C − C_start|` times that; the bound is summed
//!   over the constraints and the particles for the two values compared (links of 10 mm at
//!   `a = 0.86`: `Ψ / h²` of 18 moved by up to 5·10⁻¹³ for moves of 10⁻¹⁴ m, the bound is
//!   3·10⁻¹¹). A step whose whole promise, `−∇Ψ · d / h²`, is within twice that bound for
//!   the merit where the chain is, is not compared at all (the comparison would be decided
//!   by the rounding): the first of its parts within the bound is taken, so a pass at the
//!   minimum takes its whole step of nothing (a strip at rest for 2 s: no step halved; with
//!   the comparison kept, 22 568).
//!   So no pass raises `Ψ` by more than that: [`ThickChain::bend_halved`] counts
//!   the halvings taken, [`ThickChain::bend_stalled`] the passes in which no part lowered
//!   it and the chain stayed. Without the constraints' second slopes the passes close on
//!   the minimum at a linear rate that is slow where the law's shape is steep (measured,
//!   an arc of twelve links at `a = 0.86` let go from rest, the distance from the minimum
//!   of one substep after 8 and after 16 passes: 7.4e-6 and 1.3e-8 m with `μ` 6667 Pa and
//!   a substep of 1/240 s, 4.6e-8 and 3.4e-11 m at 1/3840 s; 1.5e-6 and 5.4e-7 m with `μ`
//!   1000 Pa at 1/1920 s, the slowest found; with `τ = 0.05 s` 1.5e-11 m or less after 8:
//!   `tests/analytic_thick_chain_bend_step.rs`, against the minimum found apart in `f64`;
//!   the test asks these distances with a quarter over, so a slower step is refused).
//!   Known limits of this step: the passes settle to what `Ψ / h²` resolves, about 10⁻⁹ m
//!   near the wall of the law; and the slow case above is slow because the matrix leaves
//!   out the constraints' second slopes (Newton's step with them takes 4 passes there in
//!   `f64`); that matrix is not in the library.
//!   Between walls, with a bending law, the walls are in that step. Each sample of a link
//!   has the wall constraint `C = d(p) − r(l) ≥ 0`. A pass holds the constraints of the
//!   samples short of their radius and of those with a multiplier from the pass before, and
//!   its step `d` and their multipliers `μ` (forces) solve `K d − ∇Cᵀ μ = −∇Ψ / h²` with
//!   `C + ∇C d = 0` (`K` the matrix above): the step to the minimum of the pass's model of
//!   `Ψ` among the positions the walls' constraints, taken to the first order, allow. It is
//!   solved by the walls' own system `(∇C K⁻¹ ∇Cᵀ) μ = −C − ∇C K⁻¹ r`: `K` is factored in
//!   band once a pass, each constraint held is one substitution through the factors, and
//!   then comes a system as large as their number, with no stiffness of the walls
//!   anywhere. The multipliers are the `μ ≥ 0` that leave no held constraint
//!   short to the first order and press only where one ends at zero
//!   (`w = (∇C K⁻¹ ∇Cᵀ) μ + C + ∇C K⁻¹ r ≥ 0`, `μ w = 0`): the least point over `μ ≥ 0` of
//!   `½ μᵀ (∇C K⁻¹ ∇Cᵀ) μ + (C + ∇C K⁻¹ r)ᵀ μ`. The search walks down that quadratic from no
//!   constraint held: the shortest constraint is held and the held ones solved together; a
//!   held one whose multiplier would not stay above zero is let go where it reaches zero (a
//!   wall does not pull); one the others already hold (two samples of a link at a flat
//!   wall with a third between them: a pivot below 2⁻²⁴ of its entry) is passed over, and
//!   where it is short all the same (the samples' values disagree by the field's rounding)
//!   it takes the place of one of them. Every step lowers the quadratic, so the search
//!   ends, with the multipliers whenever there are any (a search that let the most
//!   negative go and held the shortest again came round to the same two sets on the eight
//!   samples of one link at one wall, and the substep was refused). The system starts with the samples short of their radius or
//!   with a multiplier, and every other sample within reach of a wall is then read against
//!   the step: one the step would leave short (`C + ∇C d < 0` by more than the value is
//!   known to, with the slope of where the pass starts) has its row added, the shortest
//!   first and of two equally short the one with the lower index, and the system is solved
//!   again until the step leaves no sample within reach short. Without this a sample
//!   resting a hair off its wall with no multiplier was no row of the system: with the
//!   head link of a chain standing at a wall 0.5 µm off it while links further back were
//!   pressed on a floor, the step moved that link's samples 0.5 mm into the wall, the
//!   merit rose at every part of the step tried, and the substep was refused.
//!   The turns are bounded (four a constraint and four more), and a
//!   pass that meets the bound takes the step of its last set and is counted
//!   ([`ThickChain::walls_unsettled`]). The part of the step taken is judged on
//!   `Ψ / h²` plus a price on the samples' shortfall, `ν Σ max(0, −C)` with `ν` twice the
//!   largest multiplier (the exact penalty: any factor above one prices a shortfall above
//!   what closing it saves, and where the passes end does not depend on it); the
//!   constraint's rounding in that sum's bound is the field's, an `f32` distance at a point
//!   given as `f32`s. Where the passes no longer move the chain, `∇Ψ = Σ μ ∇C` with every
//!   `μ ≥ 0` and `μ C = 0`: the first-order conditions of the minimum of `Ψ` among the
//!   positions the walls allow.
//!   The step's matrix also takes the one second slope of the walls' constraints that is
//!   positive: a sample held with the multiplier `μ` presses its link thinner as it
//!   stretches, `2 μ r / l²` along the link (at a press of 6 kN on a link of 10 mm,
//!   2.4·10⁶ N/m against the masses' 3.7·10⁵; without it the step overshot along the link).
//!   A substep ends with sweeps that only push, until one pushes nothing (8 at most): the
//!   chain is out of the walls to what the field resolves whatever the passes.
//!   Measured, an arc of radius 0.1 and 0.05 m at rest, a flat wall into its end's disc
//!   (`tests/analytic_thick_chain_bend_step.rs`, against the minimum found apart in `f64`
//!   by Newton's method on the first-order conditions and checked on what it finds; the
//!   wall's field is an `f32`'s, 7.5·10⁻⁹ m there): the wall 0.2 and 1 mm in at 1/960 s,
//!   the chain 5.8·10⁻¹⁰ to 1.2·10⁻⁹ m from that minimum after 16 and after 64 passes,
//!   nothing of the slope of `Ψ` left by the constraints at zero to four places, and the
//!   wall's press after 16 passes its press after 64 to 10⁻¹¹ of it; the wall 1, 4 and 5 mm
//!   in at 1/960 and 1/240 s, 5.8·10⁻¹⁰ to 4.4·10⁻⁹ m from the minimum after 64 passes, no
//!   pass without a step, the press after 16 passes within 10⁻⁴ of that after 64; a wall
//!   5 mm out of reach changes no bit of the substep, and one 0.2 mm off, 0.05 mm off or
//!   touching is met where that minimum says.
//!   What a substep between walls asks of the chain: no sample deeper in a wall than a
//!   substep moves a particle, half the least radius (the bound `TooFast` holds the
//!   particles to). The walls' constraints are held from within that depth, and a chain
//!   that starts a substep with a sample deeper was put there, not brought there: it is
//!   refused ([`ThickChainError::Invalid`] of `"walls"`), as is a substep one of whose
//!   passes cannot settle the walls ([`ThickChainError::WallsUnsettled`]: no part of the
//!   pass's step could be taken with a constraint held, or the search for the walls'
//!   multipliers did not end in its solves) or one in which the walls ask for what no push
//!   gives ([`ThickChainError::Pinched`]: no multipliers exist); a refused substep leaves
//!   the chain as it was.
//!   Known limit: past that depth the passes are not shown to settle. Measured with the
//!   refusal off: 8 mm in settles in every case (8.8·10⁻⁹ m or less from the minimum, no
//!   step halved); 16 mm in settles for the arc of radius 0.1 m (1.5·10⁻⁸ m after 64
//!   passes, the press after 16 passes 2.6·10⁻³ off) and at 1/240 s, and for the arc of
//!   radius 0.05 m at 1/960 s (a press of 6 kN) 58 passes of 64 take no step. The test
//!   that asks that scene to settle is kept and not run
//!   (`a_chain_put_deeper_in_a_wall_than_a_substep_reaches_settles_at_the_minimum`).
//!   What this replaced: until 2026-11-28 the walls pushed the particles after each pass's
//!   step and the pushes were summed into where the particles' inertia would leave them,
//!   never taken back and each along the slope it was made on. A constraint's slope has the
//!   term of the link thinning as it stretches (`r / l` along the link, 2 for the links
//!   measured) and turns as the chain moves: 18 % to all of the slope of `Ψ` was left. With
//!   multipliers kept, lowered, and put along the slopes of now, but still taking turns with
//!   the step, the same minimum was reached at a linear rate in the passes (after 16, the
//!   scenes 1 mm in the wall 9.3·10⁻⁶ and 2.4·10⁻⁵ m from it, the press 1 % off). With the
//!   walls as rows of the step held by a stiffness (the augmented Lagrangian, 64 times what
//!   the masses give a constraint) the four scenes measured agreed with the minimum to
//!   1.8·10⁻⁹ m at 16 passes and the same at a quarter of the stiffness, and at four times
//!   it 54 passes of 64 took no step and the walls' press came out zero: a stiffness that
//!   works is a tuned number, so the walls are held exactly.
//!   The step of the multipliers of all the constraints at once that this replaces (the
//!   matrix `(1 + γ) G W Gᵀ + diag(α / h²)`, each multiplier put along its slope of now
//!   before the step) is the same matrix seen from the constraints, taken whole: near the
//!   wall of the law it overshot, and `Ψ` rose from pass to pass with the step still
//!   pointing down it (the same arc at 1/3840 s: `Ψ` fell for 5 passes and rose in the 11
//!   after, the chain 1.9e-5 m from the minimum at 16), and putting the multipliers along
//!   the slopes of now carried a joint past the wall at larger substeps, which were then
//!   halved unseen.
//!   Two things this is for. Stepped constraint by constraint along the slope where the
//!   chain was when each step was taken, the sum of the steps is not the last slope times
//!   the multiplier, and the rest state is off by a share that goes with `(ω h)²` and that
//!   more passes do not remove (measured, a couple bending ten links of 10 mm, 20 mm in
//!   half-width, to `a = 0.5`: the joints turned 5.1, 1.5 and 0.36 % too far at 16, 32 and
//!   64 substeps of 1/60 s, the same at 16 and 64 passes; the energy of a chain let go grew
//!   in 7 of 180 frames at 32 substeps). And solved joint after joint, even with the
//!   multipliers put along the slopes of now, the passes of a substep do not reach its
//!   solution when `γ` is large: with `τ = 0.05 s` (`γ = 96` at 32 substeps of 1/60 s) the
//!   first bending swing of twelve links was left, a period on, 5.4 % above what the
//!   recurrence of the Kelvin-Voigt mode leaves at 8 passes, 16 % at 16 substeps, and
//!   0.003 % at 64 passes; solved together it is within 0.003 % at 1, 8, 16 and 64 passes
//!   alike (`tests/analytic_thick_chain_bend_statics.rs`; the same to six digits with the
//!   multipliers' step and with the particles'). The links' stretches alone did
//!   not show it (a swing along a chain of twenty links: the same to four digits at 8, 16,
//!   32 and 64 passes).
//!   The law is refused with the conforming rule, which solves each link with its walls
//!   inside the link's own step.
//!   A chain without the law is solved as before, bit for bit:
//!   its links' slopes turn too little in a substep for the difference to show, and its
//!   bits are those of the chains made before the law. The walls are solved as before in
//!   either case (their projections are not kept).
//! - **Units.** SI: m, s, kg, N; planar, so masses, forces and the compliance are per metre
//!   of depth (kg/m, N/m, `α` in m²/N); `k` in 1/s.
//! - **Conservation.** A link's area is `2 r l` by the definition of `r`, exactly, down to
//!   `r_min` (below it the link is drawn wider than its area). Linear momentum is conserved
//!   by the stretch constraint; the walls and their friction take it. Energy is not
//!   conserved: the constraints are solved implicitly (backward Euler), which damps a free
//!   swing by `1 / √(1 + (ω h)²)` a substep (`ω² = (w_i + w_j) / α`, linear law), the drag `k`
//!   and the friction dissipate, and a wall projection takes the approach speed (the walls do not bounce a
//!   particle; a body thrown at a wall is flattened and springs back by its own stretch).
//! - **Range.** Planar. `α > 0`, `μ > 0` (a rigid link cannot be squeezed). The bending law
//!   needs neo-Hookean links and every joint inside `a < 1 − 2⁻²⁰`; the halvings of a
//!   substep count the joints' `(ω h)²` as the links'. A substep in
//!   which a particle would travel more than `r_min / 2`, or a link has `(ω h)² > 1/2`
//!   (`(ω h)² = (w_i + w_j) |∇C|² h² / α` at its length then), is taken in halves, again as
//!   needed up to `splits` times, and refused beyond that. Between walls the stretch and the
//!   walls are solved in turn, and what a pass leaves unsolved grows with `(ω h)²`: with
//!   `splits = 0` the caller keeps it small (measured, with the largest `(ω h)²` of the
//!   chain's links, pushed 5 and 10 % below the least push that can feed it into a narrower
//!   channel: not fed at 0.50 and 0.69, a chain of 80 links creeping in at 1.0 and fed at
//!   1.44 and above, a chain of 40 links not fed up to 1.44). Entering a
//!   passage: a chain of rest width `w0` is fed into a frictionless channel of half-width
//!   `c < r0` only by a push that pays for the energy of the squeeze. Pushed on its tail by
//!   `F` (neo-Hookean law), the part outside is shortened to `λ_F` with `T(λ_F) = −F`, and
//!   the chain goes in when `F λ_F > (W(λc) − W(λ_F)) w0`, `λc = r0 / c`: with `q = λ_F²`,
//!   `q² + (λc² + λc⁻²) q − 3 = 0` and the least push is `μ w0 (λ_F⁻³ − λ_F)` (`0.609 μ w0`
//!   at `λc = 5/3`). Under a body force `a` on a chain of density `ρ` and length `L` the same
//!   balance reads about `a ρ L > W(λc)`: a passage narrower than the body sets a least push
//!   in proportion to the shear modulus. A particle may travel at
//!   most `r_min / 2` in a substep before the constraints
//!   ([`ThickChainError::TooFast`]), which with the sample spacing keeps a wall from passing
//!   between samples; a passage narrower than `2 r_min` is closed to the chain. A link
//!   stretched beyond 2048 samples (or, under the conforming rule, beyond `l0 reach`), a link
//!   of no length, a field value that is not a number
//!   and an invalid argument are refused; a refused step changes nothing. The distance field
//!   must not overstate the distance (Lipschitz constant at most 1); it is read in `f32`.
//!   The chain's own arithmetic is `Fix128`; the field is the caller's and is read in `f32`,
//!   so a run is the same bits on every machine when the field is made of the basic IEEE
//!   operations (`+ − × ÷ √`, comparisons), and not when it calls a platform's mathematical
//!   library. Across machines this is stated, not yet tested.
//! - **Approximations.** A link has one radius along its length (the outline steps between
//!   links). Without a bending law the body has no bending stiffness; with it the
//!   curvature is taken as one value over a joint's share of the chain (exact for a chain
//!   bent evenly; a clamped chain under its weight sags above the beam's
//!   `q L⁴ / (8 B)` by about `2.1 / N` for `N` links), and what keeps links far apart along
//!   the chain from overlapping is not part of it. The body has no shear and no rotary
//!   inertia; its thickness follows its
//!   length at once (no inertia across the link). Between samples the outline may be in a
//!   wall by at most `r − √(r² − s² / 4)`, `s ≤ r_min / 2` the spacing. A link's one radius is
//!   that of its narrowest sample, so where a passage narrows the squeeze is paid a link at a
//!   time: the mean push is the closed form of the Range, the largest lump is above it,
//!   and a link that clears its lump jumps on and loses the speed to the drag (measured at
//!   a resolved step, a mouth from 30 to 12 mm half-width over 0.1 m for a 20 mm body, the
//!   tail moved slowly: the largest push 3.3, 1.7 and 1.2 times the closed form with links
//!   of 20, 10 and 5 mm, the push's work 1.57, 1.22 and 1.04 times the energy taken, and
//!   the energy taken over the way equal to the closed form to four digits). The wall's slope is
//!   taken over `±r_min / 8`, so the chain is centred between two walls to that width. The
//!   wall projections are not accumulated: what the last pass of an iteration leaves is
//!   carried to the next substep. The stretch and the walls are solved in turn, so at rest
//!   between walls a link is left a little short of the walls' length and the walls carry
//!   a little less than `T l / c`, by a share that goes with `(ω h)²`. It is a property
//!   of the state the turn-taking settles in, not of unfinished passes: more passes do not
//!   remove it (measured, links of 10 mm held from 100 to 54 mm wide at `(ω h)² = 0.13`: the
//!   walls' force over `T l / c` for one link 0.764, 0.873, 0.888, 0.889 and 0.889 with 1, 2,
//!   4, 8 and 16 passes, flat from 8; for six links 0.94 to 0.97 with 4 passes and 0.94 to
//!   0.98 with 16; the links up to 0.46 % short with 4 passes). The squeeze friction is low
//!   by the same share.
//! - **Validation.** `tests/analytic_thick_chain.rs::a_link_of_fixed_area_is_thinner_when_longer::a_hanging_link_stretches_by_its_compliance_times_the_weight::a_free_link_swings_on_the_backward_euler_solution_whatever_the_iterations::a_chain_in_a_narrow_channel_is_longer_by_the_ratio_of_the_widths::a_chain_sliding_on_a_floor_stops_after_the_coulomb_distance::a_chain_held_thin_by_a_channel_stops_after_the_squeeze_friction_distance::a_chain_driven_through_a_wider_pipe_stays_out_of_the_walls::a_chain_driven_through_a_narrower_pipe_is_squeezed_and_comes_back::a_run_repeats_bit_for_bit::a_refused_chain_or_step_changes_nothing` `tests/analytic_thick_chain_neo_hookean.rs::a_hanging_link_settles_where_the_neo_hookean_tension_is_its_weight::a_small_stretch_meets_the_plane_strain_modulus::a_standing_link_is_shortened_to_where_the_tension_is_minus_its_weight::a_neo_hookean_chain_held_thin_stops_after_the_squeeze_friction_distance::the_stretch_law_is_part_of_the_state::held_by_a_channel_a_chain_comes_to_rest_and_the_walls_carry_most_of_its_tension` `tests/analytic_thick_chain_anchor.rs::a_fast_link_is_refused_without_split_substeps_and_flies_straight_with_them::a_run_that_needs_no_split_is_the_same_bits_with_and_without::a_link_thrown_at_a_floor_stops_on_it::a_link_too_stiff_for_its_substep_is_given_the_halvings_that_resolve_it::a_free_link_with_inner_friction_swings_on_the_recurrence_of_its_implicit_step::the_fixed_tail_keeps_its_bits_through_a_pull_between_walls::every_free_link_of_a_pulled_chain_is_where_its_tension_is_the_pull::the_reach_in_a_channel_under_less_than_the_walls_hold_is_the_walls_hold::the_reach_in_a_channel_under_more_than_the_walls_hold_is_the_pulls_stretch::let_go_the_free_part_swings_back_on_its_first_modes_recurrence::after_the_pull_ends_the_energy_never_grows` `tests/analytic_thick_chain_entry.rs::a_chain_of_short_links_is_not_fed_below_the_push_of_its_squeeze_energy_and_is_fed_above_it::moved_slowly_the_push_works_no_less_than_the_links_take::fed_every_link_is_as_long_as_the_channel_makes_it::a_conforming_chain_pays_the_squeeze_as_it_goes_not_a_link_at_a_time::moved_slowly_a_conforming_chains_push_works_what_its_shares_take::at_rest_no_link_is_shorter_than_its_walls_make_it` `tests/analytic_thick_chain_shares.rs::a_chain_in_a_channel_is_as_long_under_either_rule::a_conforming_chain_held_thin_stops_after_the_squeeze_friction_distance::the_walls_of_a_straight_channel_do_not_change_the_momentum_along_it::held_by_a_channel_a_conforming_chain_comes_to_rest_and_the_walls_carry_its_tension::the_free_stretch_is_the_shares_equation_and_has_no_jump_across_a_mouth::the_fit_rule_is_part_of_the_state_and_needs_neo_hookean_links::a_links_samples_are_laid_out_once_for_its_reach_and_counted_as_stated::the_walls_of_these_tests_are_fields_the_chain_can_be_given::the_reach_is_part_of_the_state::walls_that_take_more_rounds_than_a_pass_has_are_counted::a_link_partly_held_presses_on_its_walls_with_what_its_held_shares_carry_above_its_tension` `tests/analytic_thick_chain_pocket.rs::let_go_at_the_open_end_a_squeezed_chain_leaves_with_no_more_than_the_squeezes_energy::between_links_held_by_a_channel_the_links_in_a_pocket_are_off_their_walls::the_walls_of_the_pocket_tests_are_fields_the_chain_can_be_given` `tests/analytic_thick_chain_bend.rs::a_chain_is_made_without_the_law_and_its_bytes_are_those_before_the_law::with_the_law_the_bytes_say_so::given_the_law_after_steps_a_chain_is_the_chain_made_in_that_state_with_the_law::a_straight_chain_held_by_two_particles_does_not_move_by_a_bit::off_its_line_either_way_a_straight_chain_runs_mirrored_bit_for_bit::what_cannot_be_bent_is_refused_when_the_law_is_set::a_step_that_meets_a_fold_is_refused_and_writes_nothing::a_chain_of_one_link_has_no_joint_and_swings_as_without_the_law::the_law_is_refused_with_the_conforming_fit` `tests/analytic_thick_chain_bend_statics.rs::a_couple_bends_the_inner_links_to_the_arc_of_least_energy_gently::a_couple_bends_the_inner_links_to_the_arc_of_least_energy_halfway_to_the_fold::a_couple_bends_the_inner_links_to_the_arc_of_least_energy_near_the_fold::the_arc_under_a_couple_is_the_same_whatever_the_substep_and_the_passes::a_clamped_chain_sags_by_the_discrete_statics_and_nears_the_beam_as_its_links_shorten::pushed_along_below_the_buckling_load_a_clamped_chain_leans_by_the_beam_columns_share::pushed_along_above_the_buckling_load_a_clamped_chain_leaves_its_line::at_rest_under_a_dead_load_the_load_on_every_particle_is_the_slope_of_the_energy::let_go_bent_and_stretched_the_energy_never_grows::let_go_a_little_off_its_line_the_head_swings_with_the_first_modes_period::with_a_retardation_time_the_bending_swing_dies_at_the_kelvin_voigt_rate_whatever_the_passes::with_a_retardation_time_the_stretch_swing_dies_at_the_kelvin_voigt_rate_whatever_the_passes::let_down_onto_a_floor_from_a_fixed_tail_no_link_turns_back::pushed_with_twenty_times_the_buckling_load_no_joint_reaches_the_radius_of_its_half_width::a_joint_whose_thicker_link_alone_is_past_the_radius_of_its_half_width_is_refused` `tests/analytic_thick_chain_bend_step.rs::the_reference_minimum_is_a_minimum_and_the_scenes_are_near_the_wall::near_the_wall_no_pass_of_a_substep_raises_its_potential::near_the_wall_the_passes_of_a_substep_close_on_its_minimum` `tests/analytic_thick_chain_wall_corner.rs::the_recorded_state_is_the_one_described::a_substep_between_a_floor_and_a_wall_is_taken_with_the_head_at_the_wall::a_substep_at_a_wall_alone_is_taken_with_the_head_at_the_wall` `tests/analytic_thick_chain_restore.rs::a_snapshot_restores_to_the_same_bytes::a_restored_chain_steps_as_the_chain_it_was_taken_of::bytes_that_are_not_a_snapshot_are_refused`
//! - **Tiers.** L0 only.

use crate::math::Fix128;
use crate::sdf_collider::SdfQuery;

#[cfg(not(feature = "std"))]
use alloc::vec;
#[cfg(not(feature = "std"))]
use alloc::vec::Vec;

/// A point or a vector of the plane.
pub type P2 = [Fix128; 2];

const ZERO2: P2 = [Fix128::ZERO, Fix128::ZERO];

/// The most samples a link may need (its length over half the least radius).
const MAX_SAMPLES: i64 = 2048;
/// The most times the walls of a run of links are solved in a pass (a link whose wall would
/// pull is taken off it each time).
const WALL_ROUNDS: usize = 8;

fn add(a: P2, b: P2) -> P2 {
    [a[0] + b[0], a[1] + b[1]]
}

fn sub(a: P2, b: P2) -> P2 {
    [a[0] - b[0], a[1] - b[1]]
}

fn scale(a: P2, s: Fix128) -> P2 {
    [a[0] * s, a[1] * s]
}

fn dot(a: P2, b: P2) -> Fix128 {
    a[0] * b[0] + a[1] * b[1]
}

/// `(−v_y, v_x)`: `v` turned a quarter to the left.
fn perp(v: P2) -> P2 {
    [-v[1], v[0]]
}

/// Below this `a²` the bending law's shape is summed as a series, above it taken from the
/// logarithm: 1/16.
fn bend_switch() -> Fix128 {
    Fix128::ONE.shr_bits(4)
}

/// The terms of the series of [`bend_shape`]: with `a² < 1/16` what is left out is below
/// `16⁻¹⁹ / 41 < 2⁻⁸¹`.
const BEND_TERMS: i64 = 18;

/// A joint is folded from `a = 1 − 2⁻²⁰` on: the wall of the law is at `a = 1`, and the
/// shape's slope `1 / (1 − a²)` stays below `2²⁰` on this side of it.
fn bend_limit() -> Fix128 {
    Fix128::ONE - Fix128::ONE.shr_bits(20)
}

/// The shape of the bending law and its slope: `g(a) = (artanh(a) / a − 1) / a²` and
/// `g′(a) = (1 / (1 − a²) − 3 g) / a`, for `|a| < 1` (`g(0) = 1/3`, `g′(0) = 0`): by
/// [`bend_shape_series`] with `a² < 1/16`, by [`bend_shape_log`] from there on.
fn bend_shape(a: Fix128) -> (Fix128, Fix128) {
    if a * a < bend_switch() {
        bend_shape_series(a)
    } else {
        bend_shape_log(a)
    }
}

/// [`bend_shape`] as the series `g = Σ a²ⁿ / (2n + 3)`, `g′ = Σ 2n a²ⁿ⁻¹ / (2n + 3)` to
/// [`BEND_TERMS`]: for small `a`, where the closed form cancels (at `a = 10⁻⁵` half an ulp
/// of the logarithm is 3·10⁻⁴ of `g − 1/3`).
fn bend_shape_series(a: Fix128) -> (Fix128, Fix128) {
    let a2 = a * a;
    // Horner from the last term: g = 1/3 + a²(1/5 + a²(1/7 + …)); g′ likewise in a² with
    // the weights 2n / (2n + 3), times a
    let (mut g, mut slope) = (Fix128::ZERO, Fix128::ZERO);
    for n in (0..=BEND_TERMS).rev() {
        g = g * a2 + Fix128::from_ratio(1, 2 * n + 3);
        if n > 0 {
            slope = slope * a2 + Fix128::from_ratio(2 * n, 2 * n + 3);
        }
    }
    (g, slope * a)
}

/// [`bend_shape`] in closed form, `artanh(a) = ln((1 + a) / (1 − a)) / 2` with
/// [`Fix128::ln`]: for `a` away from 0 (and below 1).
fn bend_shape_log(a: Fix128) -> (Fix128, Fix128) {
    let a2 = a * a;
    let size = a.abs();
    let artanh = ((Fix128::ONE + size) / (Fix128::ONE - size)).ln().half();
    let g = (artanh / size - Fix128::ONE) / a2;
    let slope = (Fix128::ONE / (Fix128::ONE - a2) - (g + g + g)) / a;
    (g, slope)
}

/// One joint's bending constraint where the chain is: its value, its slope on the three
/// particles (the one before, the joint's, the one after).
struct BendTerm {
    value: Fix128,
    slope: [P2; 3],
    /// how many units of 2⁻⁶⁴ the value's rounding may be
    fine: Fix128,
}

/// A constraint of a substep's solve with a bending law: a link's stretch (two particles
/// from `first`) or a joint (three), its value and slope where the chain is, and its
/// stiffness `1 / α` (one over its compliance).
#[derive(Clone, Copy)]
struct Row {
    first: usize,
    count: usize,
    slope: [P2; 3],
    value: Fix128,
    stiff: Fix128,
    /// how many units of 2⁻⁶⁴ the value's rounding may be: the value is built from products
    /// of the links' offsets, which the arithmetic holds to one unit whatever their size
    fine: Fix128,
    live: bool,
}

/// A sample of a link at its wall in a substep with a bending law: the link, where along it
/// (0 at its first particle, 1 at its second) and the wall's multiplier there after the last
/// pass (a force, never below zero).
#[derive(Clone, Copy)]
struct Lean {
    link: usize,
    t: Fix128,
    held: Fix128,
}

/// The biased exponent field (bits 23..31 of an `f32`) of the largest magnitude among three
/// finite values. The largest magnitude has the largest field, so the fields are compared
/// as integers and no float is compared: the sign bit is not part of the field, a zero and
/// a subnormal have field 0, and an infinity or a NaN (field 255) is not finite and is
/// refused by the caller before this is read.
fn largest_exponent_field(a: f32, b: f32, c: f32) -> u32 {
    let field = |v: f32| (v.to_bits() >> 23) & 0xff;
    field(a).max(field(b)).max(field(c))
}

/// A wall's constraint where the chain is: the sample (its place among the substep's
/// samples), its link, the constraint's value `C = d(p) − r(l)`, how many units of 2⁻⁶⁴ the
/// value's rounding may be (the field is an `f32`'s), and its slope in its link's two
/// particles (zero where it was not asked for).
#[derive(Clone, Copy)]
struct WallRow {
    sample: usize,
    link: usize,
    value: Fix128,
    fine: Fix128,
    slope: [P2; 2],
}

/// What a metre of a sample's shortfall costs in the merit a step between walls is judged
/// on, over the largest of the walls' multipliers (the exact penalty of the constraints:
/// any factor above one prices a shortfall above what closing it saves).
const WALL_PRICE: i64 = 2;

/// A pivot of the walls' own system below this share of its diagonal entry (2⁻²⁴) is a
/// constraint the others already hold (two samples of one link at a flat wall with a third
/// between them): it is left out of that pass's step.
const WALL_PIVOT_BITS: u32 = 24;

/// How far from the diagonal the matrix of a substep's step reaches, in the coordinates'
/// order along the chain (two to a particle): a joint ties a particle to the next but one,
/// so a coordinate to the fifth after it, nothing further.
const BAND: usize = 5;

/// The parts of a step that are tried, each half the one before, the whole step first.
const STEP_PARTS: u32 = 5;

/// What a part of a step must lower the merit by, as a share of what the merit's slope
/// along the step promises for that part.
fn step_share() -> Fix128 {
    Fix128::from_ratio(1, 10_000)
}

/// A count of units of 2⁻⁶⁴ (the arithmetic's step) as the number it bounds, rounded up.
fn units(count: Fix128) -> Fix128 {
    Fix128 {
        hi: 0,
        lo: count.hi.unsigned_abs() + 1,
    }
}

/// A symmetric system given in band (`band[i][b]` the entry of rows `i` and `i − b`,
/// `b < W`), factored as `L D Lᵀ` in the rows' order: no square root, the same operations
/// in the same order whatever the entries. A pass solves one system for many right sides
/// (the step without walls, then one per wall row held), and the factors are the same for
/// all of them: they are worked out once and each right side is only substituted through.
struct BandFactors<const W: usize> {
    /// `L`, a row's entries below its diagonal (`low[i][b]` the entry of rows `i` and `i − b`)
    low: Vec<[Fix128; W]>,
    /// `D`
    pivot: Vec<Fix128>,
}

impl<const W: usize> BandFactors<W> {
    /// The factors of `band`. None when a pivot is not positive (the system is not
    /// positive definite to the arithmetic's resolution).
    fn of(band: &[[Fix128; W]]) -> Option<Self> {
        let n = band.len();
        let reach = W - 1;
        let mut low = vec![[Fix128::ZERO; W]; n];
        let mut pivot = vec![Fix128::ZERO; n];
        for i in 0..n {
            for back in (1..=reach.min(i)).rev() {
                let j = i - back;
                let mut entry = band[i][back];
                for further in back + 1..=reach.min(i) {
                    let k = i - further;
                    if j - k <= reach {
                        entry = entry - low[i][further] * pivot[k] * low[j][j - k];
                    }
                }
                low[i][back] = entry / pivot[j];
            }
            let mut entry = band[i][0];
            for back in 1..=reach.min(i) {
                entry = entry - low[i][back] * low[i][back] * pivot[i - back];
            }
            if entry <= Fix128::ZERO {
                return None;
            }
            pivot[i] = entry;
        }
        Some(Self { low, pivot })
    }

    /// The solution for the right side `right`: down `L`, across `D`, up `Lᵀ`.
    fn solve(&self, right: &[Fix128]) -> Vec<Fix128> {
        let n = self.pivot.len();
        let reach = W - 1;
        let mut out = right.to_vec();
        for i in 0..n {
            for back in 1..=reach.min(i) {
                out[i] = out[i] - self.low[i][back] * out[i - back];
            }
        }
        for (value, pivot) in out.iter_mut().zip(&self.pivot) {
            *value = *value / *pivot;
        }
        for i in (0..n).rev() {
            for back in 1..=reach.min(n - 1 - i) {
                out[i] = out[i] - self.low[i + back][back] * out[i + back];
            }
        }
        out
    }
}

/// The solution of a symmetric system given in band for one right side
/// ([`BandFactors`]: factored, then substituted through). None when a pivot is not
/// positive (the system is not positive definite to the arithmetic's resolution).
fn solve_band<const W: usize>(band: &[[Fix128; W]], right: &[Fix128]) -> Option<Vec<Fix128>> {
    Some(BandFactors::of(band)?.solve(right))
}

/// The solution of the walls' own system of a pass, `matrix` symmetric and not negative,
/// over the rows `kept` (the others' unknowns are zero): elimination in the rows' order,
/// the same operations whatever the entries. A kept row whose pivot is not above
/// [`WALL_PIVOT_BITS`] of its diagonal entry is a constraint the rows before it already
/// hold: it is passed over, its unknown zero. The elimination from nothing: the lib tests'
/// reference for what [`HeldRows`] keeps and extends.
#[cfg(test)]
fn solve_walls(matrix: &[Vec<Fix128>], wanted: &[Fix128], kept: &[bool]) -> Vec<Fix128> {
    let m = wanted.len();
    let mut a: Vec<Vec<Fix128>> = matrix.to_vec();
    let mut b = wanted.to_vec();
    let mut used = kept.to_vec();
    for k in 0..m {
        if !used[k] {
            continue;
        }
        if a[k][k] <= matrix[k][k].shr_bits(WALL_PIVOT_BITS) {
            used[k] = false;
            continue;
        }
        for i in k + 1..m {
            if !used[i] {
                continue;
            }
            let share = a[i][k] / a[k][k];
            let (above, below) = a.split_at_mut(i);
            for (entry, pivot_row) in below[0][k..].iter_mut().zip(&above[k][k..]) {
                *entry = *entry - share * *pivot_row;
            }
            b[i] = b[i] - share * b[k];
        }
    }
    let mut out = vec![Fix128::ZERO; m];
    for k in (0..m).rev() {
        if !used[k] {
            continue;
        }
        let mut sum = b[k];
        for j in k + 1..m {
            if used[j] {
                sum = sum - a[k][j] * out[j];
            }
        }
        out[k] = sum / a[k][k];
    }
    out
}

/// The multipliers of the rows `rows` alone, eliminated in that order ([`solve_walls`] of
/// their part of `matrix` with `right` as what is wanted of them): one per row, zero for a
/// row passed over. The elimination from nothing: what [`HeldRows`] extends row by row,
/// kept as the lib tests' reference for it.
#[cfg(test)]
fn solve_rows(matrix: &[Vec<Fix128>], right: &[Fix128], rows: &[usize]) -> Vec<Fix128> {
    let part: Vec<Vec<Fix128>> = rows
        .iter()
        .map(|&i| rows.iter().map(|&j| matrix[i][j]).collect())
        .collect();
    let wanted: Vec<Fix128> = rows.iter().map(|&i| right[i]).collect();
    solve_walls(&part, &wanted, &vec![true; rows.len()])
}

/// The elimination of the rows the search holds, kept between its steps: the rows are
/// eliminated in the order they were held (a row whose pivot is not above
/// [`WALL_PIVOT_BITS`] of its diagonal entry is a constraint the rows before it already
/// hold: it is passed over, its multiplier zero), so holding one
/// more row adds that row's elimination to what is there and repeats nothing, and letting
/// a row go redoes only the rows held after it. Every number is the one an elimination of
/// the same rows from nothing gives, by the same operations in the same order.
struct HeldRows<'a> {
    matrix: &'a [Vec<Fix128>],
    /// the rows, in the order held
    rows: Vec<usize>,
    /// per row, its eliminated entries from its own column on (`upper[k][c − k]` the entry
    /// of the `k`th row in the `c`th row's column)
    upper: Vec<Vec<Fix128>>,
    /// per row, its share of each row before it (zero for a row passed over)
    shares: Vec<Vec<Fix128>>,
    /// per row, whether it has a pivot (false: passed over)
    used: Vec<bool>,
}

impl<'a> HeldRows<'a> {
    fn new(matrix: &'a [Vec<Fix128>]) -> Self {
        Self {
            matrix,
            rows: Vec::new(),
            upper: Vec::new(),
            shares: Vec::new(),
            used: Vec::new(),
        }
    }

    /// Holds `new` after the rows held.
    fn push(&mut self, new: usize) {
        let k = self.rows.len();
        // the new row's column in the rows before it
        for p in 0..k {
            let mut entry = self.matrix[self.rows[p]][new];
            for q in 0..p {
                if self.used[q] {
                    entry = entry - self.shares[p][q] * self.upper[q][k - q];
                }
            }
            self.upper[p].push(entry);
        }
        // the new row
        let mut row: Vec<Fix128> = self.rows.iter().map(|&j| self.matrix[new][j]).collect();
        row.push(self.matrix[new][new]);
        let mut shares = vec![Fix128::ZERO; k];
        for p in 0..k {
            if !self.used[p] {
                continue;
            }
            let share = row[p] / self.upper[p][0];
            // (the row before has its entries from its own column to the new one)
            for (entry, above) in row[p..].iter_mut().zip(&self.upper[p]) {
                *entry = *entry - share * *above;
            }
            shares[p] = share;
        }
        self.used
            .push(row[k] > self.matrix[new][new].shr_bits(WALL_PIVOT_BITS));
        self.upper.push(vec![row[k]]);
        self.shares.push(shares);
        self.rows.push(new);
    }

    /// Lets go the row at `place` in the order held: the rows held after it are
    /// eliminated again, in their order.
    fn remove(&mut self, place: usize) {
        let later: Vec<usize> = self.rows[place + 1..].to_vec();
        self.rows.truncate(place);
        self.upper.truncate(place);
        self.shares.truncate(place);
        self.used.truncate(place);
        for (p, row) in self.upper.iter_mut().enumerate() {
            row.truncate(place - p);
        }
        for row in later {
            self.push(row);
        }
    }

    /// The multipliers of the rows held for `right` (what is wanted, per row of the
    /// matrix): one per row in the order held, zero for a row passed over.
    fn solve(&self, right: &[Fix128]) -> Vec<Fix128> {
        let n = self.rows.len();
        let mut b: Vec<Fix128> = self.rows.iter().map(|&i| right[i]).collect();
        for k in 0..n {
            for p in 0..k {
                if self.used[p] {
                    b[k] = b[k] - self.shares[k][p] * b[p];
                }
            }
        }
        let mut out = vec![Fix128::ZERO; n];
        for k in (0..n).rev() {
            if !self.used[k] {
                continue;
            }
            let mut sum = b[k];
            for (after, above) in self.upper[k].iter().enumerate().skip(1) {
                if self.used[k + after] {
                    sum = sum - *above * out[k + after];
                }
            }
            out[k] = sum / self.upper[k][0];
        }
        out
    }
}

/// How [`hold_walls`]' search for the walls' multipliers ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum WallsHeld {
    /// With multipliers that meet the conditions
    Found,
    /// With the proof that none exist: a row is short that only a push no wall bounds would
    /// close (the walls ask for what no push gives)
    NoPush,
    /// Without an end within the solves allowed
    OutOfTurns,
}

/// The walls' multipliers of a pass: the `μ ≥ 0` with `w = matrix μ − wanted ≥ 0` and
/// `μ w = 0` row by row (`w` is what the step leaves of each constraint to the first order:
/// a held row ends at zero with a multiplier that does not pull, a row without one ends not
/// short by more than its `slack`, what the constraint's value is known to: the field's
/// rounding). They are the least point over `μ ≥ 0` of `q(μ) = ½ μᵀ matrix μ − wantedᵀ μ`,
/// and the search walks down `q` (`matrix` is symmetric and not negative, and need not be
/// positive: the samples of one link at one flat wall are rows of rank two):
///
/// - it starts with no row held. While a row without a multiplier is left short by more
///   than its slack, the shortest (of equals the first) is held and the held rows are
///   solved together ([`HeldRows`], in the order they were held);
/// - when a held row's multiplier would come out not above zero, the multipliers move
///   towards the solution only as far as the first of them reaches zero, that row is let
///   go (of rows that reach zero together, the first held), and the rest are solved again
///   (so no multiplier is ever below zero);
/// - when the row to hold is one the held rows already hold (it is passed over: its slope
///   is theirs to [`WALL_PIVOT_BITS`]) and is short all the same (the rows' values
///   disagree), its multiplier is raised and the held ones lowered along the one direction
///   that leaves every row's `w` as it is, until a held multiplier reaches zero: that row
///   is let go for the new one (of rows that reach zero together, the first held). `q` falls in proportion along it. Where no held multiplier
///   falls along it, nothing bounds `q`: no such multipliers exist (the walls ask for what
///   no push gives), and [`WallsHeld::NoPush`] is returned.
///
/// The ties are part of the rule, not left to chance: which of equals is held or let go
/// changes the rows held next and so where the search ends within `turns` (on some rows a
/// different choice gives no end by the same solve). The first in the order held is the one
/// the code's order of rows gives without a further rule, and with it the bits of a pass do
/// not depend on anything but the rows (`thick_chain_killing_tests`).
///
/// In exact arithmetic the search ends: each row held lowers `q`, and a row let go may
/// move nothing (a held multiplier already at zero) but leaves fewer rows held, so no
/// set of rows held comes twice; it ends with the conditions met whenever multipliers
/// that meet them exist. With the rounding of the solves the bound is `turns`: at most
/// that many solves are made, and with no end by then [`WallsHeld::OutOfTurns`] is
/// returned. Either way the
/// multipliers so far come with it, none below zero (the caller counts it; the next pass
/// starts from where that step leaves the chain).
fn hold_walls(
    matrix: &[Vec<Fix128>],
    wanted: &[Fix128],
    slack: &[Fix128],
    turns: usize,
) -> (Vec<Fix128>, WallsHeld) {
    let m = wanted.len();
    let mut weights = vec![Fix128::ZERO; m];
    // the rows held, in the order they were held, with their elimination
    let mut held = HeldRows::new(matrix);
    let mut solves = 0;
    loop {
        // the shortest row without a multiplier
        let mut shortest: Option<(usize, Fix128)> = None;
        for i in 0..m {
            if held.rows.contains(&i) {
                continue;
            }
            // (only the rows held have a multiplier; the sum of fixed-point products is
            // exact, so their order does not matter)
            let mut left = -wanted[i];
            for &j in &held.rows {
                left = left + matrix[i][j] * weights[j];
            }
            if left < -slack[i] && shortest.is_none_or(|(_, s)| left < s) {
                shortest = Some((i, left));
            }
        }
        let Some((new, _)) = shortest else {
            return (weights, WallsHeld::Found);
        };
        if solves == turns {
            return (weights, WallsHeld::OutOfTurns);
        }
        held.push(new);
        let mut solved = held.solve(wanted);
        solves += 1;
        if solved[held.rows.len() - 1].is_zero() {
            // the row is the held rows' own: along the direction that leaves every `w` as
            // it is, the first held multiplier to reach zero makes room for it
            held.remove(held.rows.len() - 1);
            if solves == turns {
                return (weights, WallsHeld::OutOfTurns);
            }
            let column: Vec<Fix128> = (0..m).map(|j| matrix[j][new]).collect();
            let shares = held.solve(&column);
            solves += 1;
            let mut first: Option<(usize, Fix128)> = None;
            for (place, &i) in held.rows.iter().enumerate() {
                if shares[place] > Fix128::ZERO {
                    let reach = weights[i] / shares[place];
                    if first.is_none_or(|(_, least)| reach < least) {
                        first = Some((place, reach));
                    }
                }
            }
            let Some((gone, reach)) = first else {
                return (weights, WallsHeld::NoPush);
            };
            for (place, &i) in held.rows.iter().enumerate() {
                let lowered = weights[i] - reach * shares[place];
                weights[i] = if lowered > Fix128::ZERO {
                    lowered
                } else {
                    Fix128::ZERO
                };
            }
            weights[held.rows[gone]] = Fix128::ZERO;
            weights[new] = reach;
            held.remove(gone);
            held.push(new);
            if solves == turns {
                return (weights, WallsHeld::OutOfTurns);
            }
            solved = held.solve(wanted);
            solves += 1;
        }
        loop {
            // the held row whose multiplier reaches zero first on the way to the solution
            let mut first: Option<(usize, Fix128)> = None;
            for (place, &i) in held.rows.iter().enumerate() {
                if solved[place] > Fix128::ZERO {
                    continue;
                }
                let part = weights[i] / (weights[i] - solved[place]);
                if first.is_none_or(|(_, least)| part < least) {
                    first = Some((place, part));
                }
            }
            let Some((gone, part)) = first else {
                for (place, &i) in held.rows.iter().enumerate() {
                    weights[i] = solved[place];
                }
                break;
            };
            for (place, &i) in held.rows.iter().enumerate() {
                let moved = weights[i] + part * (solved[place] - weights[i]);
                weights[i] = if moved > Fix128::ZERO {
                    moved
                } else {
                    Fix128::ZERO
                };
            }
            weights[held.rows[gone]] = Fix128::ZERO;
            held.remove(gone);
            if held.rows.is_empty() {
                break;
            }
            if solves == turns {
                return (weights, WallsHeld::OutOfTurns);
            }
            solved = held.solve(wanted);
            solves += 1;
        }
    }
}

#[cfg(test)]
std::thread_local! {
    /// What each pass between walls ended with, for the lib's tests: the rows with a
    /// multiplier, the least multiplier of any sample, the shortest the step leaves a
    /// sample without one (its value's rounding added: negative is short), and the
    /// furthest it leaves a sample with one from its wall.
    static WALL_PASSES: std::cell::RefCell<Vec<(usize, Fix128, Fix128, Fix128)>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

/// The samples a step would leave short of their wall, in the order their rows are added
/// to the walls' system: the shortest first, and of two equally short the one with the
/// lower index. `left` is, per free sample, its index and what the step leaves of its
/// constraint to the first order; `slack` what that value is known to (the field's
/// rounding). The order is part of the result (the rows are eliminated in it), so it is
/// fixed here and not left to the order the samples are met in.
fn rows_to_add(left: &[(usize, Fix128, Fix128)]) -> Vec<usize> {
    let mut short: Vec<(Fix128, usize)> = left
        .iter()
        .filter(|(_, value, slack)| *value < -*slack)
        .map(|(sample, value, _)| (*value, *sample))
        .collect();
    short.sort_by(|a, b| a.0.cmp(&b.0).then(a.1.cmp(&b.1)));
    short.into_iter().map(|(_, sample)| sample).collect()
}

/// The solves [`hold_walls`] may make for `rows` rows: a row held takes one, a row let go
/// or exchanged one or two more, and four a row and four more is some ten times what the
/// cases of its oracle take.
fn wall_turns(rows: usize) -> usize {
    4 * rows + 4
}

/// The settings of a [`ThickChain`]; [`ThickChain::new`] checks them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ThickChainConfig {
    /// Substeps to a step, at least 1
    pub substeps: u32,
    /// Constraint passes to a substep, at least 1
    pub iterations: u32,
    /// Gravity, m/s²
    pub gravity: P2,
    /// The law of a link's stretch
    pub stretch: ThickChainStretch,
    /// Drag, 1/s: a velocity loses `drag · h` of itself a substep
    pub drag: Fix128,
    /// Coulomb friction coefficient against the walls
    pub friction: Fix128,
    /// The least radius of a link, m, above 0: the chain's middle line keeps this far from a
    /// wall
    pub min_radius: Fix128,
    /// How often a substep may be halved when a particle would travel too far in it (0:
    /// never, the step is refused instead), at most 16
    pub splits: u32,
    /// The retardation time of the links' material, s (viscosity over stiffness, the
    /// Kelvin-Voigt solid): the stretch is resisted in proportion to its rate. 0: none
    pub relaxation: Fix128,
    /// How a link meets the walls
    pub fit: ThickChainFit,
    /// The largest stretch (length over rest length) a conforming link is sampled for: its
    /// samples are laid out once for that length (`ceil(2 l0 reach / r_min)` spans), so their
    /// number does not follow the link's length and the link's energy has no jumps in it. A
    /// link longer than `l0 reach` is refused as stretched. At least 1; not read by the disc
    /// rule
    pub reach: Fix128,
}

/// How a link answers a stretch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ThickChainStretch {
    /// Tension in proportion to the extension: `(l − l0) / compliance`
    Linear {
        /// m²/N (extension per tension, per metre of depth), above 0
        compliance: Fix128,
    },
    /// The incompressible neo-Hookean solid in plane strain: tension `shear · w0 (λ − λ⁻³)`,
    /// `λ = l / l0`, `w0` the link's rest width
    NeoHookean {
        /// The shear modulus, Pa, above 0 (a third of Young's modulus)
        shear: Fix128,
    },
}

/// How a link meets the walls.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ThickChainFit {
    /// A body of one width along a link: a disc of the link's radius fits at every sample
    Disc,
    /// A body that takes the shape of the space it has: each sample's share of the link is as
    /// long as the wall there makes it or as the link's tension makes it, whichever is more
    /// (neo-Hookean links only)
    Conforming,
}

/// How a chain answers being bent ([`ThickChain::bending`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ThickChainBend {
    /// No bending stiffness: a joint turns freely
    None,
    /// The strip's own section: at each joint the links' neo-Hookean energy over the width
    /// of a strip bent to the joint's curvature (neo-Hookean links only)
    Section,
}

/// Why a chain cannot be made or stepped.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum ThickChainError {
    /// An argument out of its range (the one named)
    Invalid(&'static str),
    /// A link of no length
    Degenerate {
        /// The link index
        link: usize,
    },
    /// A link stretched beyond the samples a link may have
    Stretched {
        /// The link index
        link: usize,
    },
    /// A particle would travel more than half the least radius in a substep
    TooFast {
        /// The particle index
        particle: usize,
    },
    /// A link (its stretch) or a joint (its bending) is too stiff for the substep at its
    /// most halvings
    TooStiff {
        /// The link index (for a joint: the index of the particle its two links share)
        link: usize,
    },
    /// With a bending law between walls, the passes did not settle the walls: no part of a
    /// pass's step could be taken with a wall's constraint held, or the search for the
    /// walls' multipliers did not end within the solves allowed
    WallsUnsettled {
        /// The first link a wall's constraint is held on
        link: usize,
    },
    /// With a bending law between walls, the walls ask of the chain what no push gives:
    /// no multipliers without a pull leave every sample within reach out of its wall to
    /// the first order. One link between two walls is not it (stretched it is thinner, and
    /// gives way); two links of a chain held at both ends, one pressed from below and the
    /// other from above, are (what thins one thickens the other)
    Pinched {
        /// The first link a wall's constraint is held on
        link: usize,
    },
    /// The distance field gave a value that is not a number at a sample of the link
    Field {
        /// The link index
        link: usize,
    },
    /// A joint bent to a radius of its half-width or less (the joint between links
    /// `joint − 1` and `joint`): the inner side of the strip would have no length
    Folded {
        /// The joint: the index of the particle the two links share
        joint: usize,
    },
    /// The distance field has walls ([`crate::sdf_collider::SdfField::walled`]): the
    /// chain reads it as a field that never overstates the distance, which a field made of
    /// separate pieces does across its walls
    WalledField,
}

/// The shares of one link under the conforming rule (see `ThickChain::shares_of`).
/// The hard wall of one link, made linear where the link is.
struct WallTerm {
    lack: Fix128,
    u: P2,
    off0: P2,
    off1: P2,
    by_walls: Fix128,
    leaning: P2,
}

struct Shares {
    weight: Vec<Fix128>,
    place: Vec<Fix128>,
    room: Vec<Fix128>,
    short: Vec<Fix128>,
    asked: Vec<Fix128>,
    need: Fix128,
}

/// The most sweeps that only push a substep with a bending law ends with.
const LAST_SWEEPS: usize = 8;

/// The pushes of the walls on a row of links, each condition made linear: link `k` is short
/// of its walls' length by `lack[k]` (not short when that is not above 0), its own push
/// lengthens it by `diag[k]` per unit, and the push of the link before or after changes its
/// length by `next[k − 1]` or `next[k]` per unit through the particle they share. Finds
/// pushes `p` with `p ≥ 0`, no link left short (`diag p + next p' − lack ≥ 0`), and a push
/// only on a link exactly at its walls' length: the links that are short start on their
/// walls; each run of links on their walls is one tridiagonal system, solved directly; a
/// link whose push comes out pulling is taken off, a link the others' pushes would leave
/// short is put on, and the systems are solved again, at most `rounds` times, in the links'
/// order. `able[k]` false keeps link `k` off (no condition of its own). Returns the pushes,
/// which links ended on their walls, and whether the last round changed nothing.
///
/// Between straight walls a push on a link shortens its neighbours (`next < 0`), every short
/// link then gets a push and none comes out pulling; where the walls turn or narrow along a
/// link the walls' part of the slopes can make `next` positive, and a short link beside a
/// strongly pushed one can come out pulling: it is then held up by its neighbour, not by its
/// own walls.
fn settle_walls(
    diag: &[Fix128],
    next: &[Fix128],
    lack: &[Fix128],
    able: &[bool],
    rounds: usize,
) -> (Vec<Fix128>, Vec<bool>, bool) {
    let links = diag.len();
    let mut on: Vec<bool> = (0..links)
        .map(|k| able[k] && lack[k] > Fix128::ZERO)
        .collect();
    let mut push = vec![Fix128::ZERO; links];
    let mut carry = vec![Fix128::ZERO; links];
    let mut partial = vec![Fix128::ZERO; links];
    let mut settled = false;
    for _ in 0..rounds {
        push.fill(Fix128::ZERO);
        let mut dropped = false;
        let mut k = 0;
        while k < links {
            if !on[k] {
                k += 1;
                continue;
            }
            let first = k;
            // forward
            let mut pivot = diag[k];
            carry[k] = next[k] / pivot;
            partial[k] = lack[k] / pivot;
            k += 1;
            while k < links && on[k] {
                pivot = diag[k] - next[k - 1] * carry[k - 1];
                if pivot <= Fix128::ZERO {
                    // not a condition of its own beside its neighbour: off its wall
                    on[k] = false;
                    dropped = true;
                    break;
                }
                carry[k] = next[k] / pivot;
                partial[k] = (lack[k] - next[k - 1] * partial[k - 1]) / pivot;
                k += 1;
            }
            // back
            let mut i = k - 1;
            push[i] = partial[i];
            while i > first {
                i -= 1;
                push[i] = partial[i] - carry[i] * push[i + 1];
            }
        }
        for k in 0..links {
            if on[k] && push[k] < Fix128::ZERO {
                on[k] = false;
                dropped = true;
            }
        }
        // a link not on its wall that the others' pushes would leave shorter than its walls
        // allow (they move the particles it shares) comes onto it
        let mut joined = false;
        for k in 0..links {
            if on[k] || !able[k] {
                continue;
            }
            let mut after = -lack[k];
            if k > 0 && on[k - 1] {
                after = after + next[k - 1] * push[k - 1];
            }
            if k + 1 < links && on[k + 1] {
                after = after + next[k] * push[k + 1];
            }
            if after < Fix128::ZERO {
                on[k] = true;
                joined = true;
            }
        }
        if !dropped && !joined {
            settled = true;
            break;
        }
    }
    (push, on, settled)
}

/// Which shares the walls hold, the weight of the others, and their stretch `λ*`:
/// `ratio = Σ ω_j max(λ*, μ_j)`. When the link is no longer than the walls ask
/// (`ratio ≤ need`), `λ*` is the least `μ_j`, its limit as the link comes down to that
/// length: the link's tension has no jump there, and the shares at the least are the free
/// ones.
#[allow(
    clippy::needless_range_loop,
    reason = "a share's index reads three rows"
)]
fn held_shares(
    ratio: Fix128,
    need: Fix128,
    weight: &[Fix128],
    asked: &[Fix128],
) -> (Vec<bool>, Fix128, Fix128) {
    let count = weight.len();
    if ratio <= need {
        let mut least = asked[0];
        for &mu in asked {
            if mu < least {
                least = mu;
            }
        }
        let mut open = Fix128::ZERO;
        let mut is_held = vec![false; count];
        for j in 0..count {
            if asked[j] > least {
                is_held[j] = true;
            } else {
                open = open + weight[j];
            }
        }
        return (is_held, open, least);
    }
    let mut is_held = vec![false; count];
    loop {
        let (mut sum, mut open) = (Fix128::ZERO, Fix128::ZERO);
        for j in 0..count {
            if is_held[j] {
                sum = sum + weight[j] * asked[j];
            } else {
                open = open + weight[j];
            }
        }
        if open.is_zero() {
            return (is_held, Fix128::ZERO, Fix128::ZERO);
        }
        let stretch = (ratio - sum) / open;
        let mut more = false;
        for j in 0..count {
            if !is_held[j] && asked[j] > stretch {
                is_held[j] = true;
                more = true;
            }
        }
        if !more {
            return (is_held, open, stretch);
        }
    }
}

/// A planar chain of links of fixed area.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ThickChain {
    config: ThickChainConfig,
    x: Vec<P2>,
    v: Vec<P2>,
    inv_mass: Vec<Fix128>,
    rest_length: Vec<Fix128>,
    area: Vec<Fix128>,
    /// the walls' press on each link in the last substep taken (read out, not state)
    wall_force: Vec<Fix128>,
    /// the passes whose hard walls were not settled within their rounds (read out, not state)
    walls_unsettled: u64,
    bend: ThickChainBend,
    /// the halvings of the steps taken with the bending law (read out, not state)
    bend_halved: u64,
    /// the passes with the bending law in which no part of the step was taken (read out,
    /// not state)
    bend_stalled: u64,
    /// The shortfall's price over the largest multiplier ([`WALL_PRICE`]).
    wall_price: i64,
    /// The most sets of the walls' rows a pass may try (no bound of its own: [`wall_turns`]).
    wall_turns_most: usize,
    /// the tries of a substep that were refused and taken again in halves (read out, not
    /// state)
    substep_retries: u64,
    /// the furthest a particle was moved along an axis by the last pass of the last substep
    /// taken (read out, not state)
    last_pass_move: Fix128,
}

/// The walls' distance at `(x, y)` in the chain's plane, asked for walls of
/// its own right before the read (a field answers through `&self` and may
/// change its walls at any time): [`ThickChainError::WalledField`] then.
fn wall_distance(
    walls: &dyn crate::sdf_collider::SdfQuery,
    x: f32,
    y: f32,
) -> Result<f32, ThickChainError> {
    if crate::sdf_collider::walled_refusal(walls).is_some() {
        return Err(ThickChainError::WalledField);
    }
    Ok(walls.query_distance(x, y, 0.0))
}

impl ThickChain {
    const SNAPSHOT_MAGIC: [u8; 4] = *b"TCHN";
    const SNAPSHOT_VERSION: u32 = 1;
    /// the version of a chain with a bending law: the law's tag follows the settings
    const SNAPSHOT_VERSION_BEND: u32 = 2;

    /// A chain through `points` at rest: each link's rest length is the distance between its
    /// ends, its area `2 · radius · length`, its mass `density` (kg/m³) times its area, half
    /// on each end.
    ///
    /// # Errors
    ///
    /// [`ThickChainError::Invalid`] for a setting out of range, fewer than two points, a
    /// radius below the least radius or a density not above 0;
    /// [`ThickChainError::Degenerate`] for two points in one place.
    pub fn new(
        config: ThickChainConfig,
        points: &[P2],
        radius: Fix128,
        density: Fix128,
    ) -> Result<Self, ThickChainError> {
        let zero = Fix128::ZERO;
        Self::settings_in_range(&config)?;
        if points.len() < 2 {
            return Err(ThickChainError::Invalid("points"));
        }
        if radius < config.min_radius {
            return Err(ThickChainError::Invalid("radius"));
        }
        if density <= zero {
            return Err(ThickChainError::Invalid("density"));
        }
        let links = points.len() - 1;
        let mut rest_length = Vec::with_capacity(links);
        let mut area = Vec::with_capacity(links);
        let mut mass = vec![zero; points.len()];
        for k in 0..links {
            let d = sub(points[k + 1], points[k]);
            let l = dot(d, d).sqrt();
            if l.is_zero() {
                return Err(ThickChainError::Degenerate { link: k });
            }
            let a = radius * l + radius * l;
            let half = (density * a).half();
            if half.is_zero() {
                return Err(ThickChainError::Invalid("density"));
            }
            mass[k] = mass[k] + half;
            mass[k + 1] = mass[k + 1] + half;
            rest_length.push(l);
            area.push(a);
        }
        Ok(Self {
            config,
            x: points.to_vec(),
            v: vec![ZERO2; points.len()],
            inv_mass: mass.iter().map(|&m| Fix128::ONE / m).collect(),
            wall_force: vec![zero; rest_length.len()],
            walls_unsettled: 0,
            bend: ThickChainBend::None,
            bend_halved: 0,
            bend_stalled: 0,
            wall_price: WALL_PRICE,
            wall_turns_most: usize::MAX,
            substep_retries: 0,
            last_pass_move: Fix128::ZERO,
            rest_length,
            area,
        })
    }

    /// The settings a chain may have, whether it is made from points or from a snapshot.
    fn settings_in_range(config: &ThickChainConfig) -> Result<(), ThickChainError> {
        let zero = Fix128::ZERO;
        if config.substeps == 0 {
            return Err(ThickChainError::Invalid("substeps"));
        }
        if config.iterations == 0 {
            return Err(ThickChainError::Invalid("iterations"));
        }
        match config.stretch {
            ThickChainStretch::Linear { compliance } if compliance <= zero => {
                return Err(ThickChainError::Invalid("compliance"));
            }
            ThickChainStretch::NeoHookean { shear } if shear <= zero => {
                return Err(ThickChainError::Invalid("shear"));
            }
            _ => {}
        }
        if config.drag < zero {
            return Err(ThickChainError::Invalid("drag"));
        }
        if config.friction < zero {
            return Err(ThickChainError::Invalid("friction"));
        }
        if config.min_radius <= zero {
            return Err(ThickChainError::Invalid("min_radius"));
        }
        if config.splits > 16 {
            return Err(ThickChainError::Invalid("splits"));
        }
        if config.relaxation < zero {
            return Err(ThickChainError::Invalid("relaxation"));
        }
        if config.fit == ThickChainFit::Conforming
            && !matches!(config.stretch, ThickChainStretch::NeoHookean { .. })
        {
            return Err(ThickChainError::Invalid("fit"));
        }
        if config.fit == ThickChainFit::Conforming && config.reach < Fix128::ONE {
            return Err(ThickChainError::Invalid("reach"));
        }
        Ok(())
    }

    /// The chain a snapshot was taken of: [`Self::snapshot`] of the result is `bytes` again,
    /// byte for byte, and a step of it is the step of the chain the snapshot was taken of.
    /// What the snapshot does not carry starts as in a chain just made: the counts read out
    /// of the steps ([`Self::walls_unsettled`], [`Self::bend_halved`], [`Self::bend_stalled`],
    /// [`Self::substep_retries`]), the walls' press ([`Self::wall_force`]) and
    /// [`Self::last_pass_move`] are zero until the chain is stepped. None of them is read by
    /// a step.
    ///
    /// # Errors
    ///
    /// [`ThickChainError::Invalid`] of `"snapshot"` for bytes that are not a snapshot: a
    /// wrong tag or version, a length that is not the one its particle count gives, a
    /// number where a tag belongs (the stretch law, the fit, the splits, the bending law),
    /// fewer than two particles, a negative inverse mass, or a rest length or an area not
    /// above 0; the error [`Self::new`] gives for a setting out of range; and the error
    /// [`Self::bending`] gives for a state the bending law refuses.
    pub fn from_snapshot(bytes: &[u8]) -> Result<Self, ThickChainError> {
        const BAD: ThickChainError = ThickChainError::Invalid("snapshot");
        const NUMBER: usize = 16;
        const SETTINGS: usize = 11;
        const HEAD: usize = 4 + 4 + 4 + 4 + 8;
        if bytes.len() < HEAD || bytes[..4] != Self::SNAPSHOT_MAGIC {
            return Err(BAD);
        }
        let word = |at: usize| {
            u32::from_le_bytes([bytes[at], bytes[at + 1], bytes[at + 2], bytes[at + 3]])
        };
        let bend = match word(4) {
            v if v == Self::SNAPSHOT_VERSION => ThickChainBend::None,
            v if v == Self::SNAPSHOT_VERSION_BEND => ThickChainBend::Section,
            _ => return Err(BAD),
        };
        let (substeps, iterations) = (word(8), word(12));
        let mut count = [0u8; 8];
        count.copy_from_slice(&bytes[16..24]);
        let particles = usize::try_from(u64::from_le_bytes(count)).map_err(|_| BAD)?;
        if particles < 2 {
            return Err(BAD);
        }
        let tags = usize::from(bend == ThickChainBend::Section);
        // the length the count gives, worked out without overflow before anything is read
        let numbers = particles
            .checked_mul(5)
            .and_then(|n| {
                (particles - 1)
                    .checked_mul(2)
                    .and_then(|m| n.checked_add(m))
            })
            .and_then(|n| n.checked_add(SETTINGS + tags))
            .ok_or(BAD)?;
        let length = numbers
            .checked_mul(NUMBER)
            .and_then(|n| n.checked_add(HEAD))
            .ok_or(BAD)?;
        if bytes.len() != length {
            return Err(BAD);
        }
        let mut at = HEAD;
        let mut take = || {
            let mut hi = [0u8; 8];
            let mut lo = [0u8; 8];
            hi.copy_from_slice(&bytes[at..at + 8]);
            lo.copy_from_slice(&bytes[at + 8..at + 16]);
            at += NUMBER;
            Fix128 {
                hi: i64::from_le_bytes(hi),
                lo: u64::from_le_bytes(lo),
            }
        };
        let gravity = [take(), take()];
        let (law, stiffness) = (take(), take());
        let stretch = if law == Fix128::ZERO {
            ThickChainStretch::Linear {
                compliance: stiffness,
            }
        } else if law == Fix128::ONE {
            ThickChainStretch::NeoHookean { shear: stiffness }
        } else {
            return Err(BAD);
        };
        let (drag, friction, min_radius) = (take(), take(), take());
        let splits = take();
        if splits.lo != 0 {
            return Err(BAD);
        }
        let splits = u32::try_from(splits.hi).map_err(|_| BAD)?;
        let relaxation = take();
        let fit = take();
        let fit = if fit == Fix128::ZERO {
            ThickChainFit::Disc
        } else if fit == Fix128::ONE {
            ThickChainFit::Conforming
        } else {
            return Err(BAD);
        };
        let reach = take();
        if bend == ThickChainBend::Section && take() != Fix128::ONE {
            return Err(BAD);
        }
        let config = ThickChainConfig {
            substeps,
            iterations,
            gravity,
            stretch,
            drag,
            friction,
            min_radius,
            splits,
            relaxation,
            fit,
            reach,
        };
        Self::settings_in_range(&config)?;
        let mut x = Vec::with_capacity(particles);
        let mut v = Vec::with_capacity(particles);
        let mut inv_mass = Vec::with_capacity(particles);
        for _ in 0..particles {
            x.push([take(), take()]);
            v.push([take(), take()]);
            let w = take();
            if w < Fix128::ZERO {
                return Err(BAD);
            }
            inv_mass.push(w);
        }
        let links = particles - 1;
        let mut rest_length = Vec::with_capacity(links);
        let mut area = Vec::with_capacity(links);
        for _ in 0..links {
            let (l, a) = (take(), take());
            if l <= Fix128::ZERO || a <= Fix128::ZERO {
                return Err(BAD);
            }
            rest_length.push(l);
            area.push(a);
        }
        let chain = Self {
            config,
            x,
            v,
            inv_mass,
            wall_force: vec![Fix128::ZERO; links],
            walls_unsettled: 0,
            bend: ThickChainBend::None,
            bend_halved: 0,
            bend_stalled: 0,
            wall_price: WALL_PRICE,
            wall_turns_most: usize::MAX,
            substep_retries: 0,
            last_pass_move: Fix128::ZERO,
            rest_length,
            area,
        };
        chain.bending(bend)
    }

    /// The chain with the bending law `bend` from now on. A chain is made with
    /// [`ThickChainBend::None`]; this is the only way to another law. It may be called at any
    /// time: the particles, their velocities and the links are unchanged, and the steps taken
    /// after it carry the law. The law is part of the state ([`Self::snapshot`]).
    ///
    /// # Errors
    ///
    /// [`ThickChainError::Invalid`] for [`ThickChainBend::Section`] on links that are not
    /// neo-Hookean (`"bend"`) or with [`ThickChainFit::Conforming`] (`"bend with the
    /// conforming fit"`); [`ThickChainError::Degenerate`] for a link of no length and
    /// [`ThickChainError::Folded`] for a joint already bent to a radius of its half-width or
    /// less (a joint folded flat among them), under `Section`.
    pub fn bending(mut self, bend: ThickChainBend) -> Result<Self, ThickChainError> {
        if bend == ThickChainBend::Section {
            if !matches!(self.config.stretch, ThickChainStretch::NeoHookean { .. }) {
                return Err(ThickChainError::Invalid("bend"));
            }
            if self.config.fit == ThickChainFit::Conforming {
                return Err(ThickChainError::Invalid("bend with the conforming fit"));
            }
            for k in 0..self.rest_length.len() {
                if self.length(k).is_zero() {
                    return Err(ThickChainError::Degenerate { link: k });
                }
            }
            self.bend = bend;
            for joint in 1..self.rest_length.len() {
                self.bend_term(joint)?;
            }
        }
        self.bend = bend;
        Ok(self)
    }

    /// The bending law.
    #[must_use]
    pub fn bend(&self) -> ThickChainBend {
        self.bend
    }

    /// How many times, since the chain was made, a pass with the bending law took a half
    /// of its step in place of the whole (a pass that took a quarter counts 2, and so on):
    /// the whole step did not lower the substep's potential as its slope promised. Read
    /// out of the steps, not part of the state.
    #[must_use]
    pub fn bend_halved(&self) -> u64 {
        self.bend_halved
    }

    /// How many passes with the bending law, since the chain was made, took no step: none
    /// of the parts tried lowered the substep's potential. Read out of the steps, not part
    /// of the state.
    #[must_use]
    pub fn bend_stalled(&self) -> u64 {
        self.bend_stalled
    }

    /// How many times, since the chain was made, a substep was refused (a particle too
    /// fast, a joint folded) and taken again in halves. Read out of the steps, not part
    /// of the state.
    #[must_use]
    pub fn substep_retries(&self) -> u64 {
        self.substep_retries
    }

    /// The furthest a particle was moved along an axis by the last pass of the last substep
    /// taken, m: what the passes of that substep left unsettled (a substep whose passes
    /// settled moves nothing in its last one). 0 before the first step. Read out of the
    /// step, not part of the state.
    #[must_use]
    pub fn last_pass_move(&self) -> Fix128 {
        self.last_pass_move
    }

    /// The settings.
    #[must_use]
    pub fn config(&self) -> ThickChainConfig {
        self.config
    }

    /// The number of particles.
    #[must_use]
    pub fn particle_count(&self) -> usize {
        self.x.len()
    }

    /// The number of links (one less than the particles).
    #[must_use]
    pub fn link_count(&self) -> usize {
        self.rest_length.len()
    }

    /// The particles' positions.
    #[must_use]
    pub fn positions(&self) -> &[P2] {
        &self.x
    }

    /// The particles' velocities.
    #[must_use]
    pub fn velocities(&self) -> &[P2] {
        &self.v
    }

    /// Puts particle `i` at `x` (its velocity is kept).
    ///
    /// # Panics
    ///
    /// When `i` is not a particle.
    pub fn set_position(&mut self, i: usize, x: P2) {
        self.x[i] = x;
    }

    /// Gives particle `i` the velocity `v`.
    ///
    /// # Panics
    ///
    /// When `i` is not a particle.
    pub fn set_velocity(&mut self, i: usize, v: P2) {
        self.v[i] = v;
    }

    /// Holds particle `i` where it is: no force or constraint moves it from now on.
    ///
    /// # Panics
    ///
    /// When `i` is not a particle.
    pub fn pin(&mut self, i: usize) {
        self.inv_mass[i] = Fix128::ZERO;
        self.v[i] = ZERO2;
    }

    /// The rest length of link `k`.
    ///
    /// # Panics
    ///
    /// When `k` is not a link.
    #[must_use]
    pub fn rest_length(&self, k: usize) -> Fix128 {
        self.rest_length[k]
    }

    /// The area of link `k`.
    ///
    /// # Panics
    ///
    /// When `k` is not a link.
    #[must_use]
    pub fn area(&self, k: usize) -> Fix128 {
        self.area[k]
    }

    /// The walls' press on link `k` in the last substep taken, N per metre of depth (the sum
    /// of the walls' forces across them, whatever their sides): `T l / c` for a link held in
    /// a channel of half-width `c`, less the substep's share stated in the MODEL section. 0
    /// before the first step and without walls. It is read out of the step, not part of the
    /// state: a chain made from a snapshot has 0 until it is stepped.
    ///
    /// # Panics
    ///
    /// When `k` is not a link.
    #[must_use]
    pub fn wall_force(&self, k: usize) -> Fix128 {
        self.wall_force[k]
    }

    /// How many passes, since the chain was made, ended with the hard walls not settled.
    /// Of the conforming rule: a link still pulling on its wall, or one left shorter than
    /// its walls allow by the others' pushes (see `walls_together`). Of a chain with a
    /// bending law: no set of the walls' constraints with no pull and none left short was
    /// found in the turns a pass may take (see the MODEL section). 0 in a run whose walls
    /// were solved as stated; anything else says a bound was met. Read out of the steps, not
    /// part of the state.
    #[must_use]
    pub fn walls_unsettled(&self) -> u64 {
        self.walls_unsettled
    }

    /// The length of link `k` now.
    ///
    /// # Panics
    ///
    /// When `k` is not a link.
    #[must_use]
    pub fn length(&self, k: usize) -> Fix128 {
        let d = sub(self.x[k + 1], self.x[k]);
        dot(d, d).sqrt()
    }

    /// The radius of link `k` now: its area over twice its length, at least the least radius
    /// (a link of no length is given the least radius).
    ///
    /// # Panics
    ///
    /// When `k` is not a link.
    #[must_use]
    pub fn radius(&self, k: usize) -> Fix128 {
        self.radius_at(k, self.length(k)).0
    }

    /// the radius of link `k` at length `l`, and whether the area sets it (not the floor)
    fn radius_at(&self, k: usize, l: Fix128) -> (Fix128, bool) {
        let floor = self.config.min_radius;
        if l.is_zero() {
            return (floor, false);
        }
        let r = self.area[k] / (l + l);
        if r > floor {
            (r, true)
        } else {
            (floor, false)
        }
    }

    /// One step of `dt` seconds with no walls and no drive.
    ///
    /// # Errors
    ///
    /// As [`Self::step_in`]; the chain is unchanged then.
    pub fn step(&mut self, dt: Fix128) -> Result<(), ThickChainError> {
        self.advance(dt, None, &[])
    }

    /// One step of `dt` seconds between the walls of `walls` (the distance to the nearest
    /// wall, positive in the free space, read at `z = 0`), each particle driven by its
    /// acceleration in `accel` (m/s², one per particle, or none at all).
    ///
    /// With a bending law ([`Self::bending`]) the chain ends each substep out of the walls,
    /// but not, as far as is shown, where its potential is least among the positions the
    /// walls allow: see "Known limit between walls" in the module's MODEL section before
    /// relying on the contact forces of a bent chain.
    ///
    /// # Errors
    ///
    /// [`ThickChainError::Invalid`] for a `dt` not above 0 or an `accel` of another length,
    /// and the errors of the range (see the module's MODEL section). The chain is unchanged
    /// then. [`ThickChainError::WalledField`] for a field with walls.
    pub fn step_in<F: SdfQuery>(
        &mut self,
        dt: Fix128,
        walls: &F,
        accel: &[P2],
    ) -> Result<(), ThickChainError> {
        if crate::sdf_collider::walled_refusal(walls).is_some() {
            return Err(ThickChainError::WalledField);
        }
        self.advance(dt, Some(walls), accel)
    }

    fn advance(
        &mut self,
        dt: Fix128,
        walls: Option<&dyn SdfQuery>,
        accel: &[P2],
    ) -> Result<(), ThickChainError> {
        if dt <= Fix128::ZERO {
            return Err(ThickChainError::Invalid("dt"));
        }
        if !accel.is_empty() && accel.len() != self.x.len() {
            return Err(ThickChainError::Invalid("accel"));
        }
        let h = dt / Fix128::from_int(i64::from(self.config.substeps));
        if (h * h).is_zero() {
            return Err(ThickChainError::Invalid("dt"));
        }
        // the substeps run on a copy: a refused one leaves the chain as it was
        let mut next = self.clone();
        for _ in 0..self.config.substeps {
            next.split_substep(h, walls, accel)?;
        }
        *self = next;
        Ok(())
    }

    /// One substep of `h`, in 2ⁿ equal parts: `n` is the least number of halvings (up to the
    /// setting) with which every link's stretch is resolved at the substep's start and no
    /// part is refused for a particle's speed. The parts of a refused try are dropped, so the
    /// result depends on the state alone.
    fn split_substep(
        &mut self,
        h: Fix128,
        walls: Option<&dyn SdfQuery>,
        accel: &[P2],
    ) -> Result<(), ThickChainError> {
        if self.config.splits == 0 {
            return self.substep(h, walls, accel);
        }
        let mut halvings = self.halvings_for_stiffness(h)?;
        let mut retries = 0u64;
        loop {
            let parts = 1i64 << halvings;
            let part = h / Fix128::from_int(parts);
            if (part * part).is_zero() {
                return Err(ThickChainError::Invalid("dt"));
            }
            let mut trial = self.clone();
            let mut refused = None;
            for _ in 0..parts {
                if let Err(error) = trial.substep(part, walls, accel) {
                    refused = Some(error);
                    break;
                }
            }
            match refused {
                None => {
                    *self = trial;
                    self.substep_retries += retries;
                    return Ok(());
                }
                Some(ThickChainError::TooFast { .. } | ThickChainError::Folded { .. })
                    if halvings < self.config.splits =>
                {
                    halvings += 1;
                    retries += 1;
                }
                Some(error) => return Err(error),
            }
        }
    }

    /// The bending constraint of the joint at particle `joint` (between links `joint − 1`
    /// and `joint`) where the chain is. The joint's energy is `(μ / 2) C²`, `C = κ S`:
    /// `κ = 2 tan(θ / 2) / l̄` its curvature (`θ` the angle the links turn by, its tangent
    /// from the links' cross and dot products; `l̄` the mean of their lengths) and
    /// `S² = Σ (A / 2) r0² (1 + λ⁻⁴ g(κ r0 / λ))` over the two links. The slope has every
    /// term: the angle's, and the lengths' through `l̄`, `λ` and `a`.
    fn bend_term(&self, joint: usize) -> Result<BendTerm, ThickChainError> {
        let folded = ThickChainError::Folded { joint };
        let (before, after) = (joint - 1, joint);
        let da = sub(self.x[joint], self.x[joint - 1]);
        let db = sub(self.x[joint + 1], self.x[joint]);
        let (la, lb) = (dot(da, da).sqrt(), dot(db, db).sqrt());
        if la.is_zero() {
            return Err(ThickChainError::Degenerate { link: before });
        }
        if lb.is_zero() {
            return Err(ThickChainError::Degenerate { link: after });
        }
        let cross = da[0] * db[1] - da[1] * db[0];
        // 1 + cos θ, times the lengths: nothing left of it when the joint is folded flat
        let open = la * lb + dot(da, db);
        if open <= Fix128::ZERO {
            return Err(folded);
        }
        let tan_half = cross / open;
        let mean = (la + lb).half();
        let kappa = (tan_half + tan_half) / mean;
        // per link: its share of S², and that share's slopes in κ and in the link's length
        let mut sum = Fix128::ZERO;
        let mut sum_kappa = Fix128::ZERO;
        let mut by_length = [Fix128::ZERO; 2];
        for (side, (k, l)) in [(before, la), (after, lb)].into_iter().enumerate() {
            let rest_radius = self.area[k] / (self.rest_length[k] + self.rest_length[k]);
            let back = self.rest_length[k] / l;
            let a = kappa * rest_radius * back;
            if a.abs() >= bend_limit() {
                return Err(folded);
            }
            let (g, g_slope) = bend_shape(a);
            let back4 = (back * back) * (back * back);
            let weight = self.area[k].half() * rest_radius * rest_radius;
            sum = sum + weight * (Fix128::ONE + back4 * g);
            sum_kappa = sum_kappa + weight * back4 * g_slope * rest_radius * back;
            by_length[side] = -(weight * back4 * (g.double().double() + a * g_slope) / l);
        }
        let s = sum.sqrt();
        if s.is_zero() {
            return Err(ThickChainError::Invalid("bend"));
        }
        let two_s = s + s;
        // dC = with_kappa dκ + κ (S_la dl_a + S_lb dl_b)
        let with_kappa = s + kappa * sum_kappa / two_s;
        // dκ = (1 + tan²) / l̄ dθ − κ / (2 l̄) (dl_a + dl_b)
        let by_angle = with_kappa * (Fix128::ONE + tan_half * tan_half) / mean;
        let shared = with_kappa * kappa / (mean + mean);
        let along_a = kappa * by_length[0] / two_s - shared;
        let along_b = kappa * by_length[1] / two_s - shared;
        // ∂θ/∂d_a = −perp(d_a) / l_a², ∂θ/∂d_b = perp(d_b) / l_b²
        let ga = add(
            scale(perp(da), -(by_angle / (la * la))),
            scale(da, along_a / la),
        );
        let gb = add(
            scale(perp(db), by_angle / (lb * lb)),
            scale(db, along_b / lb),
        );
        // the rounding of the value, in units of 2⁻⁶⁴: S is the root of a sum of four products
        // (2 / S and one), the curvature a quotient of the links' cross product (two products)
        // by their lengths' product and their dot product (five) over the mean length, each
        // length a root of two squares
        let shorter = if la < lb { la } else { lb };
        let one = Fix128::ONE;
        let fine = kappa.abs() * ((one + one) / s + one)
            + s * (Fix128::from_int(16) / (open * mean)
                + (kappa.abs() + kappa.abs()) / (shorter * mean))
            + one;
        Ok(BendTerm {
            value: kappa * s,
            slope: [scale(ga, -Fix128::ONE), sub(ga, gb), gb],
            fine,
        })
    }

    /// The shear modulus of the bending law's links (the law is set on neo-Hookean links
    /// only).
    fn bend_shear(&self) -> Fix128 {
        match self.config.stretch {
            ThickChainStretch::NeoHookean { shear } => shear,
            ThickChainStretch::Linear { .. } => Fix128::ZERO,
        }
    }

    /// The rows of the substep's constraints where the chain is, in their order along it:
    /// link 0's stretch, the joint at particle 1, link 1's stretch, the joint at particle 2,
    /// and so on (`2 N − 1` for `N` links). A row none of whose particles is free is left
    /// out of the solve (`live` false, nothing else read).
    fn rows(&self, h: Fix128) -> Result<Vec<Row>, ThickChainError> {
        let links = self.rest_length.len();
        let mut rows = Vec::with_capacity(2 * links);
        for at in 0..2 * links - 1 {
            let mut row = Row {
                first: at / 2,
                count: 2 + at % 2,
                slope: [ZERO2; 3],
                value: Fix128::ZERO,
                stiff: Fix128::ZERO,
                fine: Fix128::ZERO,
                live: false,
            };
            let mut free = Fix128::ZERO;
            for n in 0..row.count {
                free = free + self.inv_mass[row.first + n];
            }
            if !free.is_zero() {
                row.live = true;
                if at % 2 == 0 {
                    let k = at / 2;
                    let d = sub(self.x[k + 1], self.x[k]);
                    let l = dot(d, d).sqrt();
                    if l.is_zero() {
                        return Err(ThickChainError::Degenerate { link: k });
                    }
                    let u = scale(d, Fix128::ONE / l);
                    let (value, slope, _) = self.stretch_terms(k, l, h);
                    row.value = value;
                    row.stiff = match self.config.stretch {
                        ThickChainStretch::Linear { compliance } => Fix128::ONE / compliance,
                        ThickChainStretch::NeoHookean { shear } => shear * self.area[k],
                    };
                    row.slope = [scale(u, -slope), scale(u, slope), ZERO2];
                    // the length is a root of a sum of two squares (a unit over l), the value
                    // two quotients of it
                    row.fine = slope / l + Fix128::from_int(2);
                } else {
                    let term = self.bend_term(at / 2 + 1)?;
                    row.value = term.value;
                    row.stiff = self.bend_shear();
                    row.slope = term.slope;
                    row.fine = term.fine;
                }
            }
            rows.push(row);
        }
        Ok(rows)
    }

    /// The merit of a substep's step with a bending law where the chain is, of the `rows`
    /// there: the substep's potential over `h²`,
    /// `Σ m |x − x̃|² / (2 h²) + Σ [C² + γ (C − C_start)²] / (2 α)`: `per` is `1 / h`,
    /// `anchor` the particles after the velocity step (`x̃`, and what the walls have pushed
    /// them by since), `first` the rows' values where the substep started, `rate` is `γ`.
    /// With it, what its rounding may be: each constraint's term moves by its stiffness
    /// times `|C| + γ |C − C_start|` times the rounding of `C` (the row's `fine`) and by its
    /// own products' units, each particle's by its two squares'. Between walls `leaning`
    /// are the samples' constraints and `price` what a metre of shortfall costs: each
    /// sample short of its radius adds its shortfall at that price.
    #[allow(
        clippy::too_many_arguments,
        reason = "the pass's own state, handed on from where it was worked out"
    )]
    fn merit(
        &self,
        rows: &[Row],
        per: Fix128,
        rate: Fix128,
        anchor: &[P2],
        first: &[Fix128],
        leaning: &[WallRow],
        price: Fix128,
    ) -> (Fix128, Fix128) {
        let mut sum = Fix128::ZERO;
        let mut fine = Fix128::ZERO;
        for (i, at) in anchor.iter().enumerate() {
            if self.inv_mass[i].is_zero() {
                continue;
            }
            let off = scale(sub(self.x[i], *at), per);
            sum = sum + (dot(off, off) / self.inv_mass[i]).half();
            fine = fine
                + (off[0].abs() + off[1].abs() + Fix128::ONE).double() / self.inv_mass[i]
                + Fix128::ONE;
        }
        for (row, &was) in rows.iter().zip(first) {
            if !row.live {
                continue;
            }
            let change = row.value - was;
            sum = sum
                + (row.stiff * row.value * row.value + rate * (row.stiff * change) * change).half();
            fine = fine
                + row.stiff * (row.value.abs() + rate * change.abs()) * row.fine
                + rate
                + Fix128::from_int(4);
        }
        // (with no multiplier there is no price, and the walls change nothing of the merit)
        if !price.is_zero() {
            for wall in leaning {
                if wall.value < Fix128::ZERO {
                    sum = sum - price * wall.value;
                }
                fine = fine + price * wall.fine + Fix128::ONE;
            }
        }
        (sum, units(fine))
    }

    /// The system of a step of the particles with a bending law, in band over their
    /// coordinates (`band[at][back]` the entry of coordinates `at` and `at − back`, two to
    /// a particle) and its right side: the masses over `h²` and the constraints' slopes
    /// weighted by their stiffness, `M / h² + (1 + γ) Gᵀ diag(1 / α) G` (the second slopes
    /// of the merit without those of the constraints), and the merit's slope with its sign
    /// turned, `−(M (x − x̃) / h² + Gᵀ diag(1 / α) (C + γ (C − C_start)))`. A coordinate
    /// of a held particle stands alone with a step of 0. The arguments are [`Self::merit`]'s.
    fn system(
        &self,
        rows: &[Row],
        per: Fix128,
        rate: Fix128,
        anchor: &[P2],
        first: &[Fix128],
    ) -> (Vec<[Fix128; BAND + 1]>, Vec<Fix128>) {
        let mut band = vec![[Fix128::ZERO; BAND + 1]; 2 * self.x.len()];
        let mut right = vec![Fix128::ZERO; 2 * self.x.len()];
        for (i, (place, anchored)) in self.x.iter().zip(anchor).enumerate() {
            for (axis, (here, kept)) in place.iter().zip(anchored).enumerate() {
                let at = 2 * i + axis;
                if self.inv_mass[i].is_zero() {
                    band[at][0] = Fix128::ONE;
                    continue;
                }
                let mass = per * per / self.inv_mass[i];
                band[at][0] = mass;
                right[at] = -(mass * (*here - *kept));
            }
        }
        for (row, &was) in rows.iter().zip(first) {
            if !row.live {
                continue;
            }
            let pull = row.stiff * (row.value + rate * (row.value - was));
            let weight = (Fix128::ONE + rate) * row.stiff;
            for n in 0..row.count {
                let i = row.first + n;
                if self.inv_mass[i].is_zero() {
                    continue;
                }
                for axis in 0..2 {
                    let at = 2 * i + axis;
                    right[at] = right[at] - row.slope[n][axis] * pull;
                    // the entries at or before the diagonal
                    for m in 0..=n {
                        let j = row.first + m;
                        if self.inv_mass[j].is_zero() {
                            continue;
                        }
                        for other in 0..2 {
                            let to = 2 * j + other;
                            if to <= at {
                                band[at][at - to] = band[at][at - to]
                                    + weight * row.slope[n][axis] * row.slope[m][other];
                            }
                        }
                    }
                }
            }
        }
        (band, right)
    }

    /// The wall constraint of a sample where the chain is, `d(p) − r(l)`, and how many units
    /// of 2⁻⁶⁴ its rounding may be: the field tells the distance as an `f32` at a point given
    /// as `f32`s, so the value is held to a few of the last place of the largest of them.
    fn wall_gap(
        &self,
        lean: &Lean,
        walls: &dyn SdfQuery,
    ) -> Result<(Fix128, Fix128), ThickChainError> {
        let k = lean.link;
        let d = sub(self.x[k + 1], self.x[k]);
        let l = dot(d, d).sqrt();
        if l.is_zero() {
            return Err(ThickChainError::Degenerate { link: k });
        }
        let (r, _) = self.radius_at(k, l);
        let p = add(
            scale(self.x[k], Fix128::ONE - lean.t),
            scale(self.x[k + 1], lean.t),
        );
        let (px, py) = (p[0].to_f32(), p[1].to_f32());
        let far = wall_distance(walls, px, py)?;
        if !far.is_finite() {
            return Err(ThickChainError::Field { link: k });
        }
        // the last place of the largest of the three, in units of 2⁻⁶⁴ (2^(e − 23 + 64)),
        // four of them: the two coordinates, the distance and its product with the normal
        // (the distance is finite here, and a fixed-point coordinate is finite as an f32)
        let exponent = i64::from(largest_exponent_field(far, px, py)) - 127;
        let shift = (exponent + 41 + 2).clamp(0, 62);
        Ok((Fix128::from_f32(far) - r, Fix128::from_int(1i64 << shift)))
    }

    /// The walls' constraints of every sample where the chain is. `slopes` asks for the slopes
    /// of those a step holds: the samples short of their radius and those with a multiplier
    /// (false leaves every slope zero: the merit reads the values only).
    fn wall_rows(
        &self,
        leans: &[Lean],
        walls: &dyn SdfQuery,
        slopes: bool,
    ) -> Result<Vec<WallRow>, ThickChainError> {
        let mut rows = Vec::with_capacity(leans.len());
        for (sample, lean) in leans.iter().enumerate() {
            let (value, fine) = self.wall_gap(lean, walls)?;
            let held = value < Fix128::ZERO || lean.held > Fix128::ZERO;
            let slope = if slopes && held {
                let (g0, g1) = self.wall_slopes(lean.link, lean.t, walls)?;
                [g0, g1]
            } else {
                [ZERO2; 2]
            };
            rows.push(WallRow {
                sample,
                link: lean.link,
                value,
                fine,
                slope,
            });
        }
        Ok(rows)
    }

    /// The second slopes of the walls' constraints that the step's matrix takes: a sample
    /// held with the multiplier `μ` presses its link thinner as it stretches
    /// (`r = A / (2 l)`), and `−μ C` has along the link the second slope `μ r″ = 2 μ r / l²`
    /// in the link's stretch (positive: the matrix stays positive). The part across the
    /// link, `−μ r / l²`, is negative and is left out, as the second slopes of the stretch
    /// and joint constraints are. Without this term a wall pressed hard is stepped as if
    /// stretching the link cost nothing more: at 6 kN on a link of 10 mm it is 2.4·10⁶ N/m
    /// against the masses' 3.7·10⁵, the step overshot, and the passes took half a step
    /// forward and back.
    fn wall_curve(
        &self,
        band: &mut [[Fix128; BAND + 1]],
        leans: &[Lean],
    ) -> Result<(), ThickChainError> {
        for lean in leans {
            if lean.held.is_zero() {
                continue;
            }
            let k = lean.link;
            let d = sub(self.x[k + 1], self.x[k]);
            let l = dot(d, d).sqrt();
            if l.is_zero() {
                return Err(ThickChainError::Degenerate { link: k });
            }
            let (r, by_area) = self.radius_at(k, l);
            if !by_area {
                continue;
            }
            let u = scale(d, Fix128::ONE / l);
            let stiff = (lean.held * r).double() / (l * l);
            let free = [!self.inv_mass[k].is_zero(), !self.inv_mass[k + 1].is_zero()];
            for axis in 0..2 {
                for other in 0..2 {
                    let entry = stiff * u[axis] * u[other];
                    // each particle with itself, at or before the diagonal
                    for (n, is_free) in free.iter().enumerate() {
                        let (at, to) = (2 * (k + n) + axis, 2 * (k + n) + other);
                        if *is_free && to <= at {
                            band[at][at - to] = band[at][at - to] + entry;
                        }
                    }
                    // the second particle with the first
                    if free[0] && free[1] {
                        let (at, to) = (2 * (k + 1) + axis, 2 * k + other);
                        band[at][at - to] = band[at][at - to] - entry;
                    }
                }
            }
        }
        Ok(())
    }

    /// The step of a pass between walls and the walls' multipliers with it. `free` is the
    /// step without walls (`K d = r`). The constraints that may be held are those of every
    /// sample within reach of a wall. The system starts with the samples short of their
    /// radius or with a multiplier: the step `d` and their multipliers `μ` solve
    /// `K d − ∇Cᵀ μ = r`, `C + ∇C d = 0`, by the walls' own system
    /// `(∇C K⁻¹ ∇Cᵀ) μ = −C − ∇C K⁻¹ r` (`band` is `K` factored: one substitution through
    /// it per constraint held, then a system as large as their number). The multipliers are found by [`hold_walls`] (none
    /// below zero: a wall does not pull; a constraint the others already hold, a pivot
    /// below [`WALL_PIVOT_BITS`] of its entry, is left out). Then every other sample within reach is read against the step: one the
    /// step would leave short of its wall by more than its value is known to
    /// (`C + ∇C d < 0`, with the slope of where the pass starts) has its row added
    /// ([`rows_to_add`]: the shortest first), and the system is solved again, until the
    /// step leaves no sample within reach short. So the step is one the walls allow to the
    /// first order for every sample the merit reads, not only for those already at a wall.
    /// Returns the step, per sample its multiplier (zero when not held), and how the search
    /// for the multipliers ended ([`hold_walls`]; rows still to add after their rounds, one a
    /// sample within reach and one more, count as out of solves).
    fn step_between(
        &self,
        band: &BandFactors<{ BAND + 1 }>,
        right: &[Fix128],
        free: &[Fix128],
        leaning: &[WallRow],
        leans: &[Lean],
        field: &dyn SdfQuery,
    ) -> Option<(Vec<Fix128>, Vec<Fix128>, WallsHeld)> {
        let mut multipliers = vec![Fix128::ZERO; leans.len()];
        let fixed =
            |w: &WallRow| self.inv_mass[w.link].is_zero() && self.inv_mass[w.link + 1].is_zero();
        // the rows of the system, by their place in `leaning`, in the order they were added
        let mut held: Vec<usize> = (0..leaning.len())
            .filter(|&n| {
                let w = &leaning[n];
                (w.value < Fix128::ZERO || leans[w.sample].held > Fix128::ZERO) && !fixed(w)
            })
            .collect();
        // a constraint's slope over the coordinates
        let column_of = |slope: &[P2; 2], link: usize| {
            let mut column = vec![Fix128::ZERO; right.len()];
            for (n, at) in slope.iter().enumerate() {
                let i = link + n;
                if self.inv_mass[i].is_zero() {
                    continue;
                }
                column[2 * i] = at[0];
                column[2 * i + 1] = at[1];
            }
            column
        };
        // a constraint's slope along `b`: the slope of a sample of link `link` is zero
        // outside the four coordinates of the link's two particles, and a product with zero
        // adds nothing to a fixed-point sum, so only those four are read
        let along = |link: usize, a: &[Fix128], b: &[Fix128]| -> Fix128 {
            let mut sum = Fix128::ZERO;
            for at in 2 * link..2 * link + 4 {
                sum = sum + a[at] * b[at];
            }
            sum
        };
        // the slopes of the samples not in the system, worked out when first asked for
        let mut outside: Vec<Option<Vec<Fix128>>> = vec![None; leaning.len()];
        // each held constraint's slope over the coordinates, and K⁻¹ of it
        let mut slopes: Vec<Vec<Fix128>> = Vec::with_capacity(held.len());
        let mut moved: Vec<Vec<Fix128>> = Vec::with_capacity(held.len());
        let mut step = free.to_vec();
        let mut settled = WallsHeld::Found;
        // the walls' system of the rows so far: a round that adds rows adds their entries
        // (those of the rows before do not change)
        let mut matrix: Vec<Vec<Fix128>> = Vec::new();
        let mut wanted: Vec<Fix128> = Vec::new();
        let rounds = leaning.len() + 1;
        for round in 0..=rounds {
            for &n in &held[slopes.len()..] {
                let wall = &leaning[n];
                let column = match outside[n].take() {
                    Some(column) => column,
                    None => column_of(&wall.slope, wall.link),
                };
                moved.push(band.solve(&column));
                slopes.push(column);
            }
            step.copy_from_slice(free);
            multipliers.fill(Fix128::ZERO);
            let m = held.len();
            if m > 0 {
                let before = matrix.len();
                for row in &mut matrix {
                    row.resize(m, Fix128::ZERO);
                }
                matrix.resize(m, vec![Fix128::ZERO; m]);
                wanted.resize(m, Fix128::ZERO);
                for i in before..m {
                    let link = leaning[held[i]].link;
                    for j in 0..=i {
                        let entry = along(link, &slopes[i], &moved[j]);
                        matrix[i][j] = entry;
                        matrix[j][i] = entry;
                    }
                    wanted[i] = -leaning[held[i]].value - along(link, &slopes[i], free);
                }
                let slack: Vec<Fix128> = held.iter().map(|&n| units(leaning[n].fine)).collect();
                let turns = wall_turns(m).min(self.wall_turns_most);
                let (weights, found) = hold_walls(&matrix, &wanted, &slack, turns);
                settled = found;
                for i in 0..m {
                    if weights[i].is_zero() {
                        continue;
                    }
                    multipliers[leaning[held[i]].sample] = weights[i];
                    for (d, y) in step.iter_mut().zip(&moved[i]) {
                        *d = *d + weights[i] * *y;
                    }
                }
            }
            if settled != WallsHeld::Found {
                break;
            }
            // what the step leaves of every sample within reach that has no row yet
            let mut left: Vec<(usize, Fix128, Fix128)> = Vec::new();
            for (n, wall) in leaning.iter().enumerate() {
                if held.contains(&n) || fixed(wall) {
                    continue;
                }
                if outside[n].is_none() {
                    let lean = &leans[wall.sample];
                    let (g0, g1) = self.wall_slopes(lean.link, lean.t, field).ok()?;
                    outside[n] = Some(column_of(&[g0, g1], wall.link));
                }
                let column = outside[n].as_ref()?;
                left.push((
                    n,
                    wall.value + along(wall.link, column, &step),
                    units(wall.fine),
                ));
            }
            let add = rows_to_add(&left);
            if add.is_empty() {
                break;
            }
            if round == rounds {
                // more rounds than samples: no set of rows was found
                settled = WallsHeld::OutOfTurns;
                break;
            }
            held.extend(add);
        }
        #[cfg(test)]
        if settled == WallsHeld::Found {
            let (mut pressed, mut least) = (0, Fix128::ZERO);
            let (mut shortest, mut furthest) = (Fix128::ONE, Fix128::ZERO);
            for (n, wall) in leaning.iter().enumerate() {
                if fixed(wall) {
                    continue;
                }
                let column = match held.iter().position(|&h| h == n) {
                    Some(i) => slopes[i].clone(),
                    None => {
                        let lean = &leans[wall.sample];
                        let (g0, g1) = self.wall_slopes(lean.link, lean.t, field).ok()?;
                        column_of(&[g0, g1], wall.link)
                    }
                };
                let left = wall.value + along(wall.link, &column, &step);
                let multiplier = multipliers[wall.sample];
                if multiplier < least {
                    least = multiplier;
                }
                if multiplier > Fix128::ZERO {
                    pressed += 1;
                    let off = if left < Fix128::ZERO { -left } else { left };
                    if off > furthest {
                        furthest = off;
                    }
                } else if left + units(wall.fine) < shortest {
                    shortest = left + units(wall.fine);
                }
            }
            WALL_PASSES.with(|p| p.borrow_mut().push((pressed, least, shortest, furthest)));
        }
        Some((step, multipliers, settled))
    }

    /// One step of all the particles together, with a bending law (see the MODEL section):
    /// the step of [`Self::system`] where the chain is ([`solve_band`]), and of it the part
    /// [`Self::take_part`] takes; a pass that takes none is counted and leaves the chain.
    fn together(
        &mut self,
        h: Fix128,
        anchor: &[P2],
        first: &[Fix128],
        walls: Option<(&dyn SdfQuery, &mut [Lean])>,
    ) -> Result<(), ThickChainError> {
        let per = Fix128::ONE / h;
        let rate = self.config.relaxation / h;
        let rows = self.rows(h)?;
        let (band, right) = self.system(&rows, per, rate, anchor, first);
        let Some(free) = solve_band(&band, &right) else {
            return Err(ThickChainError::Degenerate { link: 0 });
        };
        let Some((field, leans)) = walls else {
            match self.take_part(h, anchor, first, &rows, &[], None, &right, &free, false) {
                Some((halvings, _)) => self.bend_halved += u64::from(halvings),
                None => self.bend_stalled += 1,
            }
            return Ok(());
        };
        let mut band = band;
        self.wall_curve(&mut band, leans)?;
        // one factoring for the pass: the step without walls and every wall row's column
        // are substituted through the same factors
        let Some(factors) = BandFactors::of(&band) else {
            return Err(ThickChainError::Degenerate { link: 0 });
        };
        let free = factors.solve(&right);
        let leaning = self.wall_rows(leans, field, true)?;
        let Some((step, multipliers, settled)) =
            self.step_between(&factors, &right, &free, &leaning, leans, field)
        else {
            return Err(ThickChainError::Degenerate { link: 0 });
        };
        // the first link a wall's constraint is held on (for what a refusal names)
        let held_on = leaning
            .iter()
            .find(|w| w.value < Fix128::ZERO || leans[w.sample].held > Fix128::ZERO)
            .map(|w| w.link);
        // without multipliers the substep is refused: none exist, or the search did not end
        // in the solves allowed
        let link = held_on.unwrap_or(0);
        match settled {
            WallsHeld::Found => {}
            WallsHeld::NoPush => {
                self.walls_unsettled += 1;
                return Err(ThickChainError::Pinched { link });
            }
            WallsHeld::OutOfTurns => {
                self.walls_unsettled += 1;
                return Err(ThickChainError::WallsUnsettled { link });
            }
        }
        // the shortfall's price: above the largest multiplier, of this pass or the last
        let mut most = Fix128::ZERO;
        for (lean, now) in leans.iter().zip(&multipliers) {
            for one in [lean.held, *now] {
                if one > most {
                    most = one;
                }
            }
        }
        let price = Fix128::from_int(self.wall_price) * most;
        for (lean, now) in leans.iter_mut().zip(&multipliers) {
            lean.held = *now;
        }
        let judged = Some((field, &*leans, price));
        match self.take_part(
            h, anchor, first, &rows, &leaning, judged, &right, &step, false,
        ) {
            Some((halvings, _)) => self.bend_halved += u64::from(halvings),
            None => {
                self.bend_stalled += 1;
                // with a wall's constraint held, a pass that can take no part of its step
                // leaves the chain short of the minimum the walls allow: refused, not kept
                if let Some(link) = held_on {
                    return Err(ThickChainError::WallsUnsettled { link });
                }
            }
        }
        Ok(())
    }

    /// Moves the chain by a part of `step` (the whole, its half, quarter, eighth or
    /// sixteenth) and says which, by its halvings: the first that lowers the merit by
    /// [`step_share`] of what the merit's slope along the step promises for that part; with
    /// none, or where what the whole step promises is itself within the merit's rounding,
    /// the first that does so to what the two merits' rounding may be, if the step does not
    /// point up the merit (then true is returned with it). With neither the chain
    /// is left where it is. A part that carries a joint past the radius of a link's
    /// half-width is not taken. `rows` and `right` are those of where the chain is;
    /// `exhaustive` works every part out even after one is taken (the same result: the
    /// later parts are only looked at when none before them is taken).
    #[allow(
        clippy::too_many_arguments,
        reason = "the pass's own state, handed on from where it was worked out"
    )]
    fn take_part(
        &mut self,
        h: Fix128,
        anchor: &[P2],
        first: &[Fix128],
        rows: &[Row],
        leaning: &[WallRow],
        walls: Option<(&dyn SdfQuery, &[Lean], Fix128)>,
        right: &[Fix128],
        step: &[Fix128],
        exhaustive: bool,
    ) -> Option<(u32, bool)> {
        let per = Fix128::ONE / h;
        let rate = self.config.relaxation / h;
        let price = walls.map_or(Fix128::ZERO, |w| w.2);
        let (here, fine_here) = self.merit(rows, per, rate, anchor, first, leaning, price);
        // the merit's slope along the step: the potential's, and between walls the price of
        // the shortfall the step closes (a held constraint ends the whole step at zero)
        let mut along = Fix128::ZERO;
        for (slope, moved) in right.iter().zip(step) {
            along = along - *slope * *moved;
        }
        for wall in leaning {
            if wall.value < Fix128::ZERO {
                along = along + price * wall.value;
            }
        }
        // where the whole step's promise is itself below what the merit resolves, the merit
        // cannot choose between the parts: the first within its rounding is taken
        let faint = -along <= fine_here + fine_here;
        // what "not up the merit" is held to: between walls a step that puts a sample back
        // on its wall from the field's last place off it climbs by that much, which is
        // within the merit's rounding there; without walls a step never points up
        let level = if walls.is_some() {
            fine_here + fine_here
        } else {
            Fix128::ZERO
        };
        let from = self.x.clone();
        let mut taken: Option<(u32, Vec<P2>)> = None;
        let mut within: Option<(u32, Vec<P2>)> = None;
        let mut part = Fix128::ONE;
        for halvings in 0..STEP_PARTS {
            for (i, x) in self.x.iter_mut().enumerate() {
                *x = [
                    from[i][0] + part * step[2 * i],
                    from[i][1] + part * step[2 * i + 1],
                ];
            }
            let leaning = match walls {
                Some((field, leans, _)) => self.wall_rows(leans, field, false),
                None => Ok(Vec::new()),
            };
            if let (Ok(rows), Ok(leaning)) = (self.rows(h), leaning) {
                let (merit, fine) = self.merit(&rows, per, rate, anchor, first, &leaning, price);
                let over = merit - (here + step_share() * part * along);
                if over <= Fix128::ZERO && !faint && taken.is_none() {
                    taken = Some((halvings, self.x.clone()));
                }
                if over <= fine_here + fine && along <= level && within.is_none() {
                    within = Some((halvings, self.x.clone()));
                }
            }
            if (taken.is_some() || (faint && within.is_some())) && !exhaustive {
                break;
            }
            part = part.half();
        }
        let resolved = taken.is_none();
        if let Some((halvings, at)) = taken.or(within) {
            self.x = at;
            Some((halvings, resolved))
        } else {
            self.x = from;
            None
        }
    }

    /// The value of link `k`'s stretch constraint at the length `l`, its slope along the
    /// link, and its compliance over `h²`.
    fn stretch_terms(&self, k: usize, l: Fix128, h: Fix128) -> (Fix128, Fix128, Fix128) {
        match self.config.stretch {
            ThickChainStretch::Linear { compliance } => {
                (l - self.rest_length[k], Fix128::ONE, compliance / (h * h))
            }
            ThickChainStretch::NeoHookean { shear } => {
                let ratio = l / self.rest_length[k];
                let back = Fix128::ONE / ratio;
                (
                    ratio - back,
                    (Fix128::ONE + back * back) / self.rest_length[k],
                    Fix128::ONE / (shear * self.area[k] * h * h),
                )
            }
        }
    }

    /// The least halvings of `h` at which every link has `(ω h)² ≤ 1/2` now,
    /// `(ω h)² = (w_i + w_j) |∇C|² h² / α`.
    fn halvings_for_stiffness(&self, h: Fix128) -> Result<u32, ThickChainError> {
        let mut halvings = 0;
        for k in 0..self.rest_length.len() {
            let both = self.inv_mass[k] + self.inv_mass[k + 1];
            let l = self.length(k);
            if both.is_zero() || l.is_zero() {
                continue;
            }
            let (_, slope, softness) = self.stretch_terms(k, l, h);
            // (ω h)² for the whole substep; a halving quarters it
            let mut stiff = both * slope * slope / softness;
            let mut needed = 0;
            while stiff > Fix128::ONE.half() {
                if needed == self.config.splits {
                    return Err(ThickChainError::TooStiff { link: k });
                }
                stiff = stiff.half().half();
                needed += 1;
            }
            if needed > halvings {
                halvings = needed;
            }
        }
        if self.bend == ThickChainBend::Section {
            let softness = Fix128::ONE / (self.bend_shear() * h * h);
            for joint in 1..self.rest_length.len() {
                let term = self.bend_term(joint)?;
                let mut stiff = Fix128::ZERO;
                for (n, slope) in term.slope.iter().enumerate() {
                    stiff = stiff + self.inv_mass[joint - 1 + n] * dot(*slope, *slope);
                }
                stiff = stiff / softness;
                let mut needed = 0;
                while stiff > Fix128::ONE.half() {
                    if needed == self.config.splits {
                        return Err(ThickChainError::TooStiff { link: joint });
                    }
                    stiff = stiff.half().half();
                    needed += 1;
                }
                if needed > halvings {
                    halvings = needed;
                }
            }
        }
        Ok(halvings)
    }

    fn substep(
        &mut self,
        h: Fix128,
        walls: Option<&dyn SdfQuery>,
        accel: &[P2],
    ) -> Result<(), ThickChainError> {
        let c = self.config;
        let start = self.x.clone();
        let whole = self.bend == ThickChainBend::Section;
        // with a bending law, the constraints' values where the substep starts
        let first: Vec<Fix128> = if whole {
            self.rows(h)?.iter().map(|row| row.value).collect()
        } else {
            Vec::new()
        };
        let reach = c.min_radius.half();
        if let (true, Some(walls)) = (whole, walls) {
            // a substep moves no particle further than `reach` (half the least radius), so a
            // sample deeper than that in a wall as the substep starts was put there, not
            // brought there: the chain is refused (the walls' constraints are held from
            // within that depth)
            for k in 0..self.rest_length.len() {
                if self.inv_mass[k].is_zero() && self.inv_mass[k + 1].is_zero() {
                    continue;
                }
                let n = self.spans(k)?;
                for j in 0..=n {
                    let sample = Lean {
                        link: k,
                        t: Fix128::from_ratio(j, n),
                        held: Fix128::ZERO,
                    };
                    // (deeper by more than the field's rounding of the value)
                    let (value, fine) = self.wall_gap(&sample, walls)?;
                    if value + units(fine) < -reach {
                        return Err(ThickChainError::Invalid("walls"));
                    }
                }
            }
        }
        let keep = {
            let k = Fix128::ONE - c.drag * h;
            if k > Fix128::ZERO {
                k
            } else {
                Fix128::ZERO
            }
        };
        for i in 0..self.x.len() {
            if self.inv_mass[i].is_zero() {
                continue;
            }
            let a = accel.get(i).copied().unwrap_or(ZERO2);
            let v = add(scale(self.v[i], keep), scale(add(c.gravity, a), h));
            let step = scale(v, h);
            if dot(step, step) > reach * reach {
                return Err(ThickChainError::TooFast { particle: i });
            }
            self.v[i] = v;
            self.x[i] = add(self.x[i], step);
        }
        let links = self.rest_length.len();
        // the samples of each link for this substep, from its length now
        let mut samples: Vec<i64> = Vec::with_capacity(links);
        if walls.is_some() {
            for k in 0..links {
                samples.push(self.spans(k)?);
            }
        }
        let mut lambda = vec![Fix128::ZERO; links];
        // with a bending law, where the particles' inertia would leave them: after the
        // velocity step
        let anchor = if whole { self.x.clone() } else { Vec::new() };
        // per link, the walls' multipliers of this substep: their sum and their sum by slope
        let mut pressed = vec![Fix128::ZERO; links];
        let mut leaned = vec![ZERO2; links];
        let conforming = c.fit == ThickChainFit::Conforming;
        // with a bending law, every sample of every link with its wall's multiplier of this
        // substep so far
        let mut leans: Vec<Lean> = Vec::new();
        if whole {
            for (k, &n) in samples.iter().enumerate() {
                for j in 0..=n {
                    leans.push(Lean {
                        link: k,
                        t: Fix128::from_ratio(j, n),
                        held: Fix128::ZERO,
                    });
                }
            }
        }
        let mut before_pass = self.x.clone();
        for pass in 0..c.iterations {
            if pass > 0 {
                // what the pass before this one moved (after the last pass: read below)
                before_pass.clone_from(&self.x);
            }
            if let (true, Some(walls)) = (conforming, walls) {
                // every link's energy, then every link's walls (as the disc rule: a pass
                // ends with the links on the walls)
                for k in 0..links {
                    // the held shares' press on the walls
                    let (press, lean) =
                        self.conform(k, samples[k], h, walls, &start, &mut lambda[k], false)?;
                    pressed[k] = pressed[k] + press;
                    leaned[k] = add(leaned[k], lean);
                }
                self.walls_together(&samples, walls, &mut pressed, &mut leaned)?;
                for k in 0..links {
                    let (press, lean) =
                        self.conform(k, samples[k], h, walls, &start, &mut lambda[k], true)?;
                    pressed[k] = pressed[k] + press;
                    leaned[k] = add(leaned[k], lean);
                }
                continue;
            }
            if whole {
                // the walls' constraints are rows of the step, with their multipliers
                self.together(h, &anchor, &first, walls.map(|w| (w, leans.as_mut_slice())))?;
                continue;
            }
            for (k, held) in lambda.iter_mut().enumerate() {
                let (w0, w1) = (self.inv_mass[k], self.inv_mass[k + 1]);
                if (w0 + w1).is_zero() {
                    continue;
                }
                let d = sub(self.x[k + 1], self.x[k]);
                let l = dot(d, d).sqrt();
                if l.is_zero() {
                    return Err(ThickChainError::Degenerate { link: k });
                }
                let u = scale(d, Fix128::ONE / l);
                let (value, slope, softness) = self.stretch_terms(k, l, h);
                let dl = if c.relaxation.is_zero() {
                    (-value - softness * *held) / ((w0 + w1) * slope * slope + softness)
                } else {
                    // the Kelvin-Voigt term: the constraint's change over the substep so far
                    let rate = c.relaxation / h;
                    let moved = dot(
                        u,
                        sub(sub(self.x[k + 1], start[k + 1]), sub(self.x[k], start[k])),
                    ) * slope;
                    (-value - softness * *held - rate * moved)
                        / ((Fix128::ONE + rate) * (w0 + w1) * slope * slope + softness)
                };
                *held = *held + dl;
                let step = [scale(u, -(w0 * slope * dl)), scale(u, w1 * slope * dl)];
                self.x[k] = add(self.x[k], step[0]);
                self.x[k + 1] = add(self.x[k + 1], step[1]);
            }
            if let Some(walls) = walls {
                for (k, &n) in samples.iter().enumerate() {
                    for j in 0..=n {
                        if let Some((push, slope)) = self.fit(k, Fix128::from_ratio(j, n), walls)? {
                            pressed[k] = pressed[k] + push;
                            leaned[k] = add(leaned[k], scale(slope, push));
                        }
                    }
                }
            }
        }
        if let (true, Some(walls)) = (whole, walls) {
            // the walls' press of the passes: a multiplier is a force, the press a force
            // times h²
            for lean in &leans {
                if lean.held.is_zero() {
                    continue;
                }
                let press = lean.held * h * h;
                pressed[lean.link] = pressed[lean.link] + press;
                let slope = self.slope_of(
                    lean.link,
                    add(
                        scale(self.x[lean.link], Fix128::ONE - lean.t),
                        scale(self.x[lean.link + 1], lean.t),
                    ),
                    walls,
                )?;
                leaned[lean.link] = add(leaned[lean.link], scale(slope, press));
            }
            // the walls have the last word: the passes leave a sample short by what its
            // multiplier has yet to close, so the substep ends with sweeps that only push, until
            // one pushes nothing (the chain is out of the walls whatever the passes)
            for _ in 0..LAST_SWEEPS {
                let mut pushed = false;
                for (k, &n) in samples.iter().enumerate() {
                    for j in 0..=n {
                        if let Some((push, slope)) = self.fit(k, Fix128::from_ratio(j, n), walls)? {
                            pressed[k] = pressed[k] + push;
                            leaned[k] = add(leaned[k], scale(slope, push));
                            pushed = true;
                        }
                    }
                }
                if !pushed {
                    break;
                }
            }
        }
        let mut furthest = Fix128::ZERO;
        for (now, was) in self.x.iter().zip(&before_pass) {
            for axis in 0..2 {
                let moved = (now[axis] - was[axis]).abs();
                if moved > furthest {
                    furthest = moved;
                }
            }
        }
        self.last_pass_move = furthest;
        // a held share pulled by its link's tension may leave the walls' press below zero
        for press in &mut pressed {
            if *press < Fix128::ZERO {
                *press = Fix128::ZERO;
            }
        }
        // a multiplier is a force times h²
        for (force, press) in self.wall_force.iter_mut().zip(&pressed) {
            *force = *press / (h * h);
        }
        let rate = Fix128::ONE / h;
        for (i, &from) in start.iter().enumerate() {
            if !self.inv_mass[i].is_zero() {
                self.v[i] = scale(sub(self.x[i], from), rate);
            }
        }
        // friction, on each link as a whole: the velocity of its centre of mass across the
        // walls' mean slope drops by at most μ times the walls' impulse over its mass (both
        // ends alike, so the stretch is untouched); a link with a held end does not slide
        let mu = c.friction;
        for k in 0..links {
            let (w0, w1) = (self.inv_mass[k], self.inv_mass[k + 1]);
            if mu.is_zero() || pressed[k].is_zero() || w0.is_zero() || w1.is_zero() {
                continue;
            }
            let share = w1 / (w0 + w1);
            let whole = add(
                scale(self.v[k], share),
                scale(self.v[k + 1], Fix128::ONE - share),
            );
            let lean = scale(leaned[k], Fix128::ONE / pressed[k]);
            let across = sub(whole, scale(lean, dot(whole, lean)));
            let speed = dot(across, across).sqrt();
            if speed.is_zero() {
                continue;
            }
            let most = mu * pressed[k] * rate * (w0 * w1 / (w0 + w1));
            let drop = if speed < most { speed } else { most };
            let change = scale(across, -(drop / speed));
            self.v[k] = add(self.v[k], change);
            self.v[k + 1] = add(self.v[k + 1], change);
        }
        Ok(())
    }

    /// The wall's slope over ±e at `p` (central differences of the distance), for link `k`.
    fn slope_of(&self, k: usize, p: P2, walls: &dyn SdfQuery) -> Result<P2, ThickChainError> {
        let e = self.config.min_radius.shr_bits(3);
        let over = Fix128::ONE / (e + e);
        let field = |q: P2| -> Result<Fix128, ThickChainError> {
            let d = wall_distance(walls, q[0].to_f32(), q[1].to_f32())?;
            if d.is_finite() {
                Ok(Fix128::from_f32(d))
            } else {
                Err(ThickChainError::Field { link: k })
            }
        };
        Ok([
            (field([p[0] + e, p[1]])? - field([p[0] - e, p[1]])?) * over,
            (field([p[0], p[1] + e])? - field([p[0], p[1] - e])?) * over,
        ])
    }

    /// The hard wall of link `k` as it is now: how far the link is short of the length its
    /// walls make it, `l0 Σ ω_j μ_j − l`, and the slope of that condition in its two ends
    /// (`∓u` along the link plus the walls' part of each end). None for a link with both
    /// ends held.
    fn wall_term(
        &self,
        k: usize,
        n: i64,
        walls: &dyn SdfQuery,
    ) -> Result<Option<WallTerm>, ThickChainError> {
        if (self.inv_mass[k] + self.inv_mass[k + 1]).is_zero() {
            return Ok(None);
        }
        let along = sub(self.x[k + 1], self.x[k]);
        let l = dot(along, along).sqrt();
        if l.is_zero() {
            return Err(ThickChainError::Degenerate { link: k });
        }
        let u = scale(along, Fix128::ONE / l);
        let rest = self.rest_length[k];
        let rest_radius = self.area[k] / (rest + rest);
        let Shares {
            weight,
            place,
            room,
            need,
            ..
        } = self.shares_of(k, n, walls)?;
        let (mut off0, mut off1) = (ZERO2, ZERO2);
        let mut by_walls = Fix128::ZERO;
        let mut leaning = ZERO2;
        for j in 0..weight.len() {
            let t = place[j];
            let p = add(scale(self.x[k], Fix128::ONE - t), scale(self.x[k + 1], t));
            let slope = self.slope_of(k, p, walls)?;
            // a held share's stretch changes by −(r_rest / d²) G per metre of its sample's way
            let by_wall = rest * weight[j] * (rest_radius / (room[j] * room[j]));
            off0 = add(off0, scale(slope, by_wall * (Fix128::ONE - t)));
            off1 = add(off1, scale(slope, by_wall * t));
            by_walls = by_walls + by_wall;
            leaning = add(leaning, scale(slope, by_wall));
        }
        Ok(Some(WallTerm {
            lack: rest * need - l,
            u,
            off0,
            off1,
            by_walls,
            leaning,
        }))
    }

    /// The hard walls of all links at once: no link is shorter than its shares held by the
    /// walls, `l ≥ l0 Σ ω_j μ_j`. Links side by side share a particle, so each one's push
    /// moves its neighbours' lengths: the pushes of a run of links on their walls are the
    /// solution of one tridiagonal system (the conditions made linear at the positions now),
    /// solved directly. A wall only pushes, and a link off its wall is no shorter than it
    /// allows: a link whose push comes out pulling is taken off its wall, a link the others'
    /// pushes would leave too short is put on it, and the system is solved again, at most
    /// [`WALL_ROUNDS`] times, in the links' order; a link still pulling then gets no push in
    /// this pass. Adds each link's press
    /// and its sum by slope.
    #[allow(
        clippy::needless_range_loop,
        reason = "a link's index reads the rows of the system and its two particles"
    )]
    fn walls_together(
        &mut self,
        samples: &[i64],
        walls: &dyn SdfQuery,
        pressed: &mut [Fix128],
        leaned: &mut [P2],
    ) -> Result<(), ThickChainError> {
        let links = self.rest_length.len();
        let mut terms = Vec::with_capacity(links);
        for k in 0..links {
            terms.push(self.wall_term(k, samples[k], walls)?);
        }
        // the system's rows: a link's own answer to its push, and what its push does to the
        // next link's length through the particle they share
        let mut diag = vec![Fix128::ZERO; links];
        let mut next = vec![Fix128::ZERO; links];
        let mut lack = vec![Fix128::ZERO; links];
        let mut able = vec![false; links];
        for k in 0..links {
            let Some(t) = &terms[k] else { continue };
            let (g0, g1) = (sub(t.off0, t.u), add(t.off1, t.u));
            diag[k] = self.inv_mass[k] * dot(g0, g0) + self.inv_mass[k + 1] * dot(g1, g1);
            lack[k] = t.lack;
            able[k] = !diag[k].is_zero();
            if let Some(Some(after)) = terms.get(k + 1) {
                next[k] = self.inv_mass[k + 1] * dot(g1, sub(after.off0, after.u));
            }
        }
        let (push, on, settled) = settle_walls(&diag, &next, &lack, &able, WALL_ROUNDS);
        if !settled {
            self.walls_unsettled += 1;
        }
        for k in 0..links {
            let Some(t) = &terms[k] else { continue };
            if !on[k] || push[k] <= Fix128::ZERO {
                continue;
            }
            let p = push[k];
            let (w0, w1) = (self.inv_mass[k], self.inv_mass[k + 1]);
            // the move per unit inverse mass first (a length times a mass, rounded once),
            // then each end's share: along the link one vector, taken from one end and given
            // to the other
            let shift = scale(t.u, p);
            self.x[k] = add(
                sub(self.x[k], scale(shift, w0)),
                scale(scale(t.off0, p), w0),
            );
            self.x[k + 1] = add(
                add(self.x[k + 1], scale(shift, w1)),
                scale(scale(t.off1, p), w1),
            );
            pressed[k] = pressed[k] + p * t.by_walls;
            leaned[k] = add(leaned[k], scale(t.leaning, p));
        }
        Ok(())
    }

    /// One pass of the conforming rule over link `k` with `n + 1` samples: the link's shares
    /// (trapezoid weights along it) are each as long as the wall there makes them,
    /// `μ_j = r_rest / d_j`, or as the link's tension does, `λ*`, whichever is more, with
    /// `l / l0 = Σ ω_j max(λ*, μ_j)`. Without `wall`: the link's energy as one constraint
    /// (the root of `Σ ω_j (m_j − 1/m_j)²`, `m_j` the larger of the two for share `j`). With
    /// it: the hard wall `l ≥ l0 Σ ω_j μ_j` and the middle line kept the least radius off the
    /// walls, on the link as it is then. Returns the walls' press on the link and its sum by
    /// slope.
    #[allow(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        clippy::needless_range_loop,
        reason = "one link's pass: the samples, the shares' stretch and the three constraints on them belong together; a sample's index reads six rows"
    )]
    fn conform(
        &mut self,
        k: usize,
        n: i64,
        h: Fix128,
        walls: &dyn SdfQuery,
        start: &[P2],
        held: &mut Fix128,
        wall: bool,
    ) -> Result<(Fix128, P2), ThickChainError> {
        let c = self.config;
        let ThickChainStretch::NeoHookean { shear } = c.stretch else {
            return Err(ThickChainError::Invalid("fit"));
        };
        let field = |p: P2| -> Result<Fix128, ThickChainError> {
            let d = wall_distance(walls, p[0].to_f32(), p[1].to_f32())?;
            if d.is_finite() {
                Ok(Fix128::from_f32(d))
            } else {
                Err(ThickChainError::Field { link: k })
            }
        };
        // the wall's slope over ±e
        let e = c.min_radius.shr_bits(3);
        let over = Fix128::ONE / (e + e);
        let slope_at = |p: P2| -> Result<P2, ThickChainError> {
            Ok([
                (field([p[0] + e, p[1]])? - field([p[0] - e, p[1]])?) * over,
                (field([p[0], p[1] + e])? - field([p[0], p[1] - e])?) * over,
            ])
        };
        let (w0, w1) = (self.inv_mass[k], self.inv_mass[k + 1]);
        let mut press = Fix128::ZERO;
        let mut lean = ZERO2;
        if (w0 + w1).is_zero() {
            return Ok((press, lean));
        }
        let along = sub(self.x[k + 1], self.x[k]);
        let l = dot(along, along).sqrt();
        if l.is_zero() {
            return Err(ThickChainError::Degenerate { link: k });
        }
        let u = scale(along, Fix128::ONE / l);
        let rest = self.rest_length[k];
        let area = self.area[k];
        let rest_radius = area / (rest + rest);
        let Shares {
            weight,
            place,
            room,
            short,
            asked,
            need,
        } = self.shares_of(k, n, walls)?;
        let count = weight.len();
        let mut slope = Vec::with_capacity(count);
        for t in &place {
            let p = add(scale(self.x[k], Fix128::ONE - *t), scale(self.x[k + 1], *t));
            slope.push(slope_at(p)?);
        }
        // what a held share's stretch changes by per metre of its sample's way along the
        // wall's slope: dμ/dp = −(r_rest / d²) G
        let turn = |j: usize| rest_radius / (room[j] * room[j]);
        if !wall {
            // the link's energy over μ A / 2 is S = Σ ω_j (m_j − 1/m_j)², m_j the held share's
            // μ_j or the free shares' λ*: one constraint C = √S with the compliance 1 / (μ A),
            // its multiplier kept through the passes whichever shares are held
            let (is_held, free, tension_stretch) = held_shares(l / rest, need, &weight, &asked);
            let term = |m: Fix128| {
                let back = Fix128::ONE / m;
                (m - back, Fix128::ONE + back * back)
            };
            let (free_value, free_rise) = if free.is_zero() {
                (Fix128::ZERO, Fix128::ZERO)
            } else {
                term(tension_stretch)
            };
            let mut sum = free * free_value * free_value;
            for j in 0..count {
                if is_held[j] {
                    let (value, _) = term(asked[j]);
                    sum = sum + weight[j] * value * value;
                }
            }
            let value = sum.sqrt();
            if !value.is_zero() {
                // dS/2 = Σ_held ω_j (m̃_j s_j − m̃* s*) dμ_j + m̃* s* d(l / l0)
                let pull_by_length = free_value * free_rise / (value * rest);
                // the slope's part along the link is one vector, taken from one end and
                // given to the other; the walls' part is each end's own
                let axial = scale(u, pull_by_length);
                let (mut off0, mut off1) = (ZERO2, ZERO2);
                let mut by_walls = Fix128::ZERO;
                let mut leaning = ZERO2;
                for j in 0..count {
                    if is_held[j] {
                        let (held_value, held_rise) = term(asked[j]);
                        let by_wall = weight[j] * (held_value * held_rise - free_value * free_rise)
                            / value
                            * turn(j);
                        off0 = sub(off0, scale(slope[j], by_wall * (Fix128::ONE - place[j])));
                        off1 = sub(off1, scale(slope[j], by_wall * place[j]));
                        by_walls = by_walls + by_wall;
                        leaning = add(leaning, scale(slope[j], by_wall));
                    }
                }
                let softness = Fix128::ONE / (shear * area * h * h);
                let (g0, g1) = (sub(off0, axial), add(off1, axial));
                let denom = w0 * dot(g0, g0) + w1 * dot(g1, g1);
                let dl = if c.relaxation.is_zero() {
                    (-value - softness * *held) / (denom + softness)
                } else {
                    let rate = c.relaxation / h;
                    let moved = dot(g0, sub(self.x[k], start[k]))
                        + dot(g1, sub(self.x[k + 1], start[k + 1]));
                    (-value - softness * *held - rate * moved)
                        / ((Fix128::ONE + rate) * denom + softness)
                };
                *held = *held + dl;
                // as above: near the walls' own length the slope is large and the step
                // small, and their product is the quantity to round, not the step times an
                // inverse mass
                let shift = scale(axial, dl);
                self.x[k] = add(sub(self.x[k], scale(shift, w0)), scale(scale(off0, dl), w0));
                self.x[k + 1] = add(
                    add(self.x[k + 1], scale(shift, w1)),
                    scale(scale(off1, dl), w1),
                );
                // the held shares press on the walls with what they carry above the tension
                press = press - dl * by_walls;
                lean = add(lean, scale(leaning, -dl));
            }
            return Ok((press, lean));
        }
        // the middle line stays the least radius off the walls
        for j in 0..count {
            if short[j].is_zero() {
                continue;
            }
            let g0 = scale(slope[j], Fix128::ONE - place[j]);
            let g1 = scale(slope[j], place[j]);
            let denom = w0 * dot(g0, g0) + w1 * dot(g1, g1);
            if denom.is_zero() {
                continue;
            }
            let push = short[j] / denom;
            self.x[k] = add(self.x[k], scale(g0, w0 * push));
            self.x[k + 1] = add(self.x[k + 1], scale(g1, w1 * push));
            press = press + push;
            lean = add(lean, scale(slope[j], push));
        }
        Ok((press, lean))
    }

    /// The spans between the samples of link `k`. The disc rule lays them out for the link's
    /// length now (at most `r_min / 2` apart); the conforming rule for the longest the link
    /// may be (`l0 reach`), so the number is the same at every length:
    /// `ceil(2 l0 reach / r_min) + 1`, the ceiling taken in Q64.64.
    ///
    /// # Errors
    ///
    /// [`ThickChainError::Stretched`] for a link beyond `l0 reach` (conforming) or beyond the
    /// samples a link may have.
    ///
    /// # Panics
    ///
    /// When `k` is not a link.
    pub fn spans(&self, k: usize) -> Result<i64, ThickChainError> {
        let c = &self.config;
        let l = self.length(k);
        let sampled = if c.fit == ThickChainFit::Conforming {
            let most = self.rest_length[k] * c.reach;
            if l > most {
                return Err(ThickChainError::Stretched { link: k });
            }
            most
        } else {
            l
        };
        let n = ((sampled + sampled) / c.min_radius).ceil();
        if n > Fix128::from_int(MAX_SAMPLES) {
            return Err(ThickChainError::Stretched { link: k });
        }
        Ok(n.hi + 1)
    }

    /// The shares of link `k` at `n + 1` samples between `walls`: trapezoid weights that add
    /// up to 1 exactly, each sample's place along the link, the wall's distance there (not
    /// below the least radius), how far the middle line is short of the least radius, the
    /// stretch the wall asks of the share (`r_rest / d`, the planar relation of a share that
    /// keeps its area: width times length), and the sum of the weights times those.
    fn shares_of(&self, k: usize, n: i64, walls: &dyn SdfQuery) -> Result<Shares, ThickChainError> {
        let floor = self.config.min_radius;
        let rest = self.rest_length[k];
        let rest_radius = self.area[k] / (rest + rest);
        let count = n as usize + 1;
        let step = Fix128::ONE / Fix128::from_int(n);
        let mut out = Shares {
            weight: Vec::with_capacity(count),
            place: Vec::with_capacity(count),
            room: Vec::with_capacity(count),
            short: Vec::with_capacity(count),
            asked: Vec::with_capacity(count),
            need: Fix128::ZERO,
        };
        let mut given = Fix128::ZERO;
        for j in 0..=n {
            let t = Fix128::from_ratio(j, n);
            let p = add(scale(self.x[k], Fix128::ONE - t), scale(self.x[k + 1], t));
            let d = wall_distance(walls, p[0].to_f32(), p[1].to_f32())?;
            if !d.is_finite() {
                return Err(ThickChainError::Field { link: k });
            }
            let d = Fix128::from_f32(d);
            // the last share takes what is left, so the weights add up to 1 exactly
            let w = if j == n {
                Fix128::ONE - given
            } else if j == 0 {
                step.half()
            } else {
                step
            };
            given = given + w;
            let (kept, lack) = if d > floor {
                (d, Fix128::ZERO)
            } else {
                (floor, floor - d)
            };
            let mu = rest_radius / kept;
            out.need = out.need + w * mu;
            out.weight.push(w);
            out.place.push(t);
            out.room.push(kept);
            out.short.push(lack);
            out.asked.push(mu);
        }
        Ok(out)
    }

    /// The stretch of link `k`'s free shares between `walls` now (the conforming rule's
    /// `λ*`: what the link's tension answers to; the least stretch the walls ask of a share
    /// when the link is no longer than they make it).
    ///
    /// # Errors
    ///
    /// [`ThickChainError::Degenerate`] for a link of no length, [`ThickChainError::Stretched`]
    /// for one beyond the samples a link may have, [`ThickChainError::Field`] for a distance
    /// that is not a number, [`ThickChainError::WalledField`] for a field with walls.
    ///
    /// # Panics
    ///
    /// When `k` is not a link.
    pub fn free_stretch<F: SdfQuery>(
        &self,
        k: usize,
        walls: &F,
    ) -> Result<Fix128, ThickChainError> {
        if crate::sdf_collider::walled_refusal(walls).is_some() {
            return Err(ThickChainError::WalledField);
        }
        let l = self.length(k);
        if l.is_zero() {
            return Err(ThickChainError::Degenerate { link: k });
        }
        let shares = self.shares_of(k, self.spans(k)?, walls)?;
        let (_, _, stretch) = held_shares(
            l / self.rest_length[k],
            shares.need,
            &shares.weight,
            &shares.asked,
        );
        Ok(stretch)
    }

    /// The wall constraint of link `k` at its sample `t`: a disc of the link's radius fits
    /// there (the wall constraint of the MODEL section). Returns the multiplier and the wall's
    /// slope when the sample was short of its radius.
    fn fit(
        &mut self,
        k: usize,
        t: Fix128,
        walls: &dyn SdfQuery,
    ) -> Result<Option<(Fix128, P2)>, ThickChainError> {
        let field = |p: P2| -> Result<Fix128, ThickChainError> {
            let d = wall_distance(walls, p[0].to_f32(), p[1].to_f32())?;
            if d.is_finite() {
                Ok(Fix128::from_f32(d))
            } else {
                Err(ThickChainError::Field { link: k })
            }
        };
        let (w0, w1) = (self.inv_mass[k], self.inv_mass[k + 1]);
        let (a, b) = (Fix128::ONE - t, t);
        let d = sub(self.x[k + 1], self.x[k]);
        let l = dot(d, d).sqrt();
        if l.is_zero() {
            return Err(ThickChainError::Degenerate { link: k });
        }
        let u = scale(d, Fix128::ONE / l);
        let (r, by_area) = self.radius_at(k, l);
        let p = add(scale(self.x[k], a), scale(self.x[k + 1], b));
        let short = field(p)? - r;
        if short >= Fix128::ZERO {
            return Ok(None);
        }
        // the wall's slope over ±e
        let e = self.config.min_radius.shr_bits(3);
        let over = Fix128::ONE / (e + e);
        let slope = [
            (field([p[0] + e, p[1]])? - field([p[0] - e, p[1]])?) * over,
            (field([p[0], p[1] + e])? - field([p[0], p[1] - e])?) * over,
        ];
        let thin = if by_area { r / l } else { Fix128::ZERO };
        let g0 = sub(scale(slope, a), scale(u, thin));
        let g1 = add(scale(slope, b), scale(u, thin));
        let denom = w0 * dot(g0, g0) + w1 * dot(g1, g1);
        if denom.is_zero() {
            return Ok(None);
        }
        let push = -short / denom;
        self.x[k] = add(self.x[k], scale(g0, w0 * push));
        self.x[k + 1] = add(self.x[k + 1], scale(g1, w1 * push));
        Ok(Some((push, slope)))
    }

    /// The slopes of the wall constraint of link `k` at its sample `t` in the link's two
    /// particles, where the chain is now.
    fn wall_slopes(
        &self,
        k: usize,
        t: Fix128,
        walls: &dyn SdfQuery,
    ) -> Result<(P2, P2), ThickChainError> {
        let field = |p: P2| -> Result<Fix128, ThickChainError> {
            let d = wall_distance(walls, p[0].to_f32(), p[1].to_f32())?;
            if d.is_finite() {
                Ok(Fix128::from_f32(d))
            } else {
                Err(ThickChainError::Field { link: k })
            }
        };
        let (a, b) = (Fix128::ONE - t, t);
        let d = sub(self.x[k + 1], self.x[k]);
        let l = dot(d, d).sqrt();
        if l.is_zero() {
            return Err(ThickChainError::Degenerate { link: k });
        }
        let u = scale(d, Fix128::ONE / l);
        let (r, by_area) = self.radius_at(k, l);
        let p = add(scale(self.x[k], a), scale(self.x[k + 1], b));
        let e = self.config.min_radius.shr_bits(3);
        let over = Fix128::ONE / (e + e);
        let slope = [
            (field([p[0] + e, p[1]])? - field([p[0] - e, p[1]])?) * over,
            (field([p[0], p[1] + e])? - field([p[0], p[1] - e])?) * over,
        ];
        let thin = if by_area { r / l } else { Fix128::ZERO };
        Ok((
            sub(scale(slope, a), scale(u, thin)),
            add(scale(slope, b), scale(u, thin)),
        ))
    }

    /// The chain's state as bytes: the settings, then per particle its position, velocity and
    /// inverse mass, then per link its rest length and area (`Q64.64`, little endian).
    #[must_use]
    pub fn snapshot(&self) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(&Self::SNAPSHOT_MAGIC);
        let version = match self.bend {
            ThickChainBend::None => Self::SNAPSHOT_VERSION,
            ThickChainBend::Section => Self::SNAPSHOT_VERSION_BEND,
        };
        out.extend_from_slice(&version.to_le_bytes());
        let c = &self.config;
        out.extend_from_slice(&c.substeps.to_le_bytes());
        out.extend_from_slice(&c.iterations.to_le_bytes());
        out.extend_from_slice(&(self.x.len() as u64).to_le_bytes());
        let mut put = |x: Fix128| {
            out.extend_from_slice(&x.hi.to_le_bytes());
            out.extend_from_slice(&x.lo.to_le_bytes());
        };
        // the stretch law: 0 and the compliance, or 1 and the shear modulus
        let (law, stiffness) = match c.stretch {
            ThickChainStretch::Linear { compliance } => (Fix128::ZERO, compliance),
            ThickChainStretch::NeoHookean { shear } => (Fix128::ONE, shear),
        };
        for x in [
            c.gravity[0],
            c.gravity[1],
            law,
            stiffness,
            c.drag,
            c.friction,
            c.min_radius,
            Fix128::from_int(i64::from(c.splits)),
            c.relaxation,
            match c.fit {
                ThickChainFit::Disc => Fix128::ZERO,
                ThickChainFit::Conforming => Fix128::ONE,
            },
            c.reach,
        ] {
            put(x);
        }
        // a chain with a bending law: the law's tag (1: the strip's section)
        if self.bend == ThickChainBend::Section {
            put(Fix128::ONE);
        }
        for i in 0..self.x.len() {
            put(self.x[i][0]);
            put(self.x[i][1]);
            put(self.v[i][0]);
            put(self.v[i][1]);
            put(self.inv_mass[i]);
        }
        for k in 0..self.rest_length.len() {
            put(self.rest_length[k]);
            put(self.area[k]);
        }
        out
    }

    /// The SHA-256 of [`Self::snapshot`]: the same on every machine for the same run.
    #[must_use]
    pub fn state_digest(&self) -> [u8; 32] {
        use sha2::{Digest, Sha256};
        Sha256::digest(self.snapshot()).into()
    }
}

// The closed-form oracles of this module (`tests/analytic_thick_chain.rs` and
// `tests/analytic_thick_chain_neo_hookean.rs`) also run as lib tests, so the module's lines
// count in the lib's coverage. `tests/analytic_thick_chain_anchor.rs` and
// `tests/analytic_thick_chain_entry.rs` are integration tests only: they settle chains over
// many frames (70 s and 80 s at opt-level 2), and the lib tests also run without
// optimisation (the minimum-toolchain job, twice), where the anchor file alone added six
// minutes to each run. Their longest tests (the two studies of the push at a mouth over
// several resolutions) are `#[ignore = "runtime: …"]` and run by the weekly job, each with a
// one-resolution test that runs every time: on the
// slowest test runner the four files added five and a half minutes to each full pass.
// `tests/analytic_thick_chain_shares.rs` (the conforming rule) runs as a lib test too; its two
// long-settling oracles are in `tests/analytic_thick_chain_pocket.rs`, an integration test only
// (four of the shares file's five minutes without optimisation).
#[cfg(test)]
#[path = "../tests/analytic_thick_chain_neo_hookean.rs"]
mod analytic_thick_chain_neo_hookean_oracle;
#[cfg(test)]
#[path = "../tests/analytic_thick_chain.rs"]
mod analytic_thick_chain_oracle;
#[cfg(test)]
#[path = "../tests/analytic_thick_chain_shares.rs"]
mod analytic_thick_chain_shares_oracle;

#[cfg(test)]
mod bend_shape_oracle {
    //! The shape of the bending law, `g(a) = (artanh(a) / a − 1) / a²`, against its series
    //! and its closed form in f64, and the two ways of taking it against each other where
    //! one hands over to the other.
    #![allow(
        clippy::float_arithmetic,
        clippy::cast_precision_loss,
        clippy::disallowed_methods,
        reason = "analytic reference: the series and the closed form are evaluated in f64"
    )]
    use super::{bend_shape, bend_shape_log, bend_shape_series, bend_switch, Fix128};

    /// oracle: the series, summed until the terms are below f64's resolution
    fn series(a: f64) -> (f64, f64) {
        let (mut g, mut slope) = (0.0, 0.0);
        for n in (0..400i32).rev() {
            g += a.powi(2 * n) / f64::from(2 * n + 3);
            if n > 0 {
                slope += f64::from(2 * n) * a.powi(2 * n - 1) / f64::from(2 * n + 3);
            }
        }
        (g, slope)
    }

    #[test]
    fn the_shape_is_the_series_of_the_law_on_both_sides_of_the_switch() {
        // the series in f64 is good to its last digits below about 0.9
        for a in [
            1.0e-9, 1.0e-5, 1.0e-3, 0.03, 0.1, 0.2, 0.2499, 0.25, 0.2501, 0.3, 0.45, 0.6, 0.8,
        ] {
            let (want_g, want_slope) = series(a);
            let at = Fix128::from_f64(a);
            let (g, slope) = bend_shape(at);
            assert!(
                (g.to_f64() / want_g - 1.0).abs() < 4.0e-15,
                "g({a}) = {}, the series {want_g}",
                g.to_f64()
            );
            // (the value read is of `at`, which is `a` to 2⁻⁶⁴: a part in 10¹⁰ at 10⁻⁹)
            assert!(
                (slope.to_f64() / want_slope - 1.0).abs() < 4.0e-15 + 1.0e-19 / a,
                "g'({a}) = {}, the series {want_slope}",
                slope.to_f64()
            );
            // the shape is even and its slope odd, to the bit (so the other side is not read
            // through a small negative number as f64)
            assert_eq!(bend_shape(-at), (g, -slope));
        }
        // near the wall the closed form in f64: g grows as the logarithm, its slope as
        // 1 / (1 − a²)
        for a in [0.95f64, 0.999, 0.999_999] {
            let want_g = (a.atanh() / a - 1.0) / (a * a);
            let want_slope = (1.0 / (1.0 - a * a) - 3.0 * want_g) / a;
            let (g, slope) = bend_shape(Fix128::from_f64(a));
            assert!((g.to_f64() / want_g - 1.0).abs() < 1.0e-12);
            assert!((slope.to_f64() / want_slope - 1.0).abs() < 1.0e-9);
        }
    }

    #[test]
    fn a_straight_joint_has_the_shape_a_third_and_no_slope_exactly() {
        assert_eq!(
            bend_shape(Fix128::ZERO),
            (Fix128::from_ratio(1, 3), Fix128::ZERO)
        );
    }

    #[test]
    fn the_series_is_taken_below_a_quarter_and_the_logarithm_from_it_on() {
        let quarter = Fix128::from_ratio(1, 4);
        let ulp = Fix128::from_raw(0, 1);
        // the switch is on a²: the last a whose square is below 1/16 as stored is four
        // ulps under a quarter (one ulp under, the square rounds to 1/16)
        let under = quarter - Fix128::from_raw(0, 4);
        assert_eq!(quarter * quarter, bend_switch());
        assert!(under * under < bend_switch());
        assert_eq!((quarter - ulp) * (quarter - ulp), bend_switch());
        for a in [
            Fix128::from_ratio(1, 64),
            Fix128::from_ratio(1, 8),
            under,
            -under,
        ] {
            assert_eq!(bend_shape(a), bend_shape_series(a));
            // (and there the two differ: the comparison above is not of a thing with itself)
            assert_ne!(bend_shape_series(a), bend_shape_log(a));
        }
        for a in [
            quarter,
            -quarter,
            quarter - ulp,
            quarter + ulp,
            Fix128::from_ratio(1, 2),
            Fix128::from_ratio(9, 10),
        ] {
            assert_eq!(bend_shape(a), bend_shape_log(a));
        }
    }

    #[test]
    fn where_one_hands_over_the_two_agree_to_the_logarithms_resolution() {
        // at a = 1/4 half an ulp of the logarithm (2⁻⁶⁵) is 2⁻⁵⁸ of g − 1/3 and what the
        // series leaves out is below 2⁻⁸¹: the two are within 2⁻⁵⁰ of each other, and the
        // slopes (a further division by a and a difference of 0.03) within 2⁻⁴⁶
        let quarter = Fix128::from_ratio(1, 4);
        let (g_series, slope_series) = bend_shape_series(quarter);
        let (g_log, slope_log) = bend_shape_log(quarter);
        assert!((g_series - g_log).abs() < Fix128::ONE.shr_bits(50));
        assert!((slope_series - slope_log).abs() < Fix128::ONE.shr_bits(46));
        // far below the switch the closed form has lost its digits: the reason for the series
        let small = Fix128::from_ratio(1, 4096);
        let lost = (bend_shape_series(small).0 - bend_shape_log(small).0).abs();
        assert!(lost > Fix128::ONE.shr_bits(40), "{}", lost.to_f64());
    }
}

#[cfg(test)]
mod band_oracle {
    //! The step of all the particles of a substep with a bending law, solved in band,
    //! against the same system put together entry by entry over every pair of coordinates
    //! and solved by elimination with pivoting, in f64; and the system's right side against
    //! the merit's slope by differences.
    #![allow(
        clippy::float_arithmetic,
        clippy::cast_precision_loss,
        clippy::needless_range_loop,
        clippy::disallowed_methods,
        reason = "independent reference: the dense solve and the merit are f64 over a few dozen rows"
    )]
    use super::{
        solve_band, Fix128, ThickChain, ThickChainBend, ThickChainConfig, ThickChainFit,
        ThickChainStretch, BAND, P2,
    };

    fn fx(v: f64) -> Fix128 {
        Fix128::from_f64(v)
    }

    /// a number in [−1, 1) from a counter (a linear congruence, the same on every run)
    fn noise(seed: &mut u64) -> f64 {
        *seed = seed
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((*seed >> 11) as f64) / ((1u64 << 52) as f64) - 1.0
    }

    const LINKS: usize = 20;
    const H: f64 = 1.0 / 60.0 / 32.0;

    /// a chain of 20 links off its line and off its lengths, three of its particles held
    /// (two together, one alone); where its inertia would leave its particles; and its
    /// constraints' values where the substep started
    fn state(seed: u64) -> (ThickChain, Vec<P2>, Vec<Fix128>) {
        let mut seed = seed;
        let cfg = ThickChainConfig {
            substeps: 32,
            iterations: 8,
            gravity: [Fix128::ZERO, Fix128::ZERO],
            stretch: ThickChainStretch::NeoHookean { shear: fx(1000.0) },
            drag: Fix128::ZERO,
            friction: Fix128::ZERO,
            min_radius: fx(0.002),
            splits: 0,
            relaxation: fx(0.05),
            fit: ThickChainFit::Disc,
            reach: Fix128::ONE,
        };
        let points: Vec<P2> = (0..=LINKS)
            .map(|i| [fx(0.01 * i as f64), Fix128::ZERO])
            .collect();
        let mut chain = ThickChain::new(cfg, &points, fx(0.02), fx(1000.0))
            .expect("a chain")
            .bending(ThickChainBend::Section)
            .expect("the law");
        chain.pin(0);
        chain.pin(1);
        chain.pin(9);
        let mut anchor = Vec::new();
        let mut places = Vec::new();
        for i in 0..=LINKS {
            let at = [
                0.01 * i as f64 + 0.001 * noise(&mut seed),
                0.0003 * noise(&mut seed),
            ];
            anchor.push([
                fx(at[0] + 0.00005 * noise(&mut seed)),
                fx(at[1] + 0.00005 * noise(&mut seed)),
            ]);
            // where the substep started: a little off where the chain is
            chain.set_position(
                i,
                [
                    fx(at[0] + 0.00003 * noise(&mut seed)),
                    fx(at[1] + 0.00003 * noise(&mut seed)),
                ],
            );
            places.push([fx(at[0]), fx(at[1])]);
        }
        let first = chain
            .rows(fx(H))
            .expect("rows")
            .iter()
            .map(|row| row.value)
            .collect();
        for (i, at) in places.into_iter().enumerate() {
            chain.set_position(i, at);
        }
        (chain, anchor, first)
    }

    /// the system's matrix with its right side as a last column, entry by entry over every
    /// pair of coordinates: `δ m / h² + (1 + γ) Σ_c g_c(a) g_c(b) / α_c` and
    /// `−(m (x − x̃) / h² + Σ_c g_c(a) (C_c + γ (C_c − C_c,start)) / α_c)`
    fn dense(chain: &ThickChain, anchor: &[P2], first: &[Fix128]) -> Vec<Vec<f64>> {
        let rows = chain.rows(fx(H)).expect("rows");
        let n = 2 * chain.x.len();
        let gamma = chain.config.relaxation.to_f64() / H;
        // each row's slope at every coordinate
        let mut g = vec![vec![0.0f64; n]; rows.len()];
        for (r, row) in rows.iter().enumerate() {
            for k in 0..row.count {
                for axis in 0..2 {
                    g[r][2 * (row.first + k) + axis] = row.slope[k][axis].to_f64();
                }
            }
        }
        let mut a = vec![vec![0.0f64; n + 1]; n];
        for at in 0..n {
            let i = at / 2;
            if chain.inv_mass[i].is_zero() {
                a[at][at] = 1.0;
                continue;
            }
            let mass = 1.0 / chain.inv_mass[i].to_f64() / (H * H);
            a[at][at] = mass;
            a[at][n] = -mass * (chain.x[i][at % 2] - anchor[i][at % 2]).to_f64();
            for (r, row) in rows.iter().enumerate() {
                let (stiff, value) = (row.stiff.to_f64(), row.value.to_f64());
                a[at][n] -= g[r][at] * stiff * (value + gamma * (value - first[r].to_f64()));
                for to in 0..n {
                    if !chain.inv_mass[to / 2].is_zero() {
                        a[at][to] += (1.0 + gamma) * stiff * g[r][at] * g[r][to];
                    }
                }
            }
        }
        a
    }

    /// Gaussian elimination with partial pivoting
    fn eliminate(mut a: Vec<Vec<f64>>) -> Vec<f64> {
        let n = a.len();
        for col in 0..n {
            let mut best = col;
            for r in col + 1..n {
                if a[r][col].abs() > a[best][col].abs() {
                    best = r;
                }
            }
            a.swap(col, best);
            for r in col + 1..n {
                let f = a[r][col] / a[col][col];
                for c in col..=n {
                    a[r][c] -= f * a[col][c];
                }
            }
        }
        let mut out = vec![0.0f64; n];
        for r in (0..n).rev() {
            let mut v = a[r][n];
            for c in r + 1..n {
                v -= a[r][c] * out[c];
            }
            out[r] = v / a[r][r];
        }
        out
    }

    #[test]
    fn a_row_none_of_whose_particles_is_free_is_left_out_of_the_solve() {
        // particles 0 and 1 are held: link 0's stretch has nothing to move and is not a row
        // of the solve (nothing of it is read); the joint at particle 1 moves particle 2
        let (chain, _, _) = state(11);
        let rows = chain.rows(fx(H)).expect("the rows");
        assert_eq!(rows.len(), 2 * LINKS - 1);
        assert!(!rows[0].live, "link 0 lies between two held particles");
        assert!(rows[0].stiff.is_zero() && rows[0].value.is_zero());
        assert!(rows[1].live && rows[2].live);
        assert_eq!(rows.iter().filter(|row| !row.live).count(), 1);
    }

    #[test]
    fn the_step_solved_in_band_is_the_step_of_the_whole_system_by_elimination() {
        let mut compared = 0;
        let mut largest = 0.0f64;
        for seed in 1..=8u64 {
            let (chain, anchor, first) = state(seed);
            let rows = chain.rows(fx(H)).expect("rows");
            let per = Fix128::ONE / fx(H);
            let rate = chain.config.relaxation / fx(H);
            let (band, right) = chain.system(&rows, per, rate, &anchor, &first);
            let got = solve_band(&band, &right).expect("positive definite");
            let want = eliminate(dense(&chain, &anchor, &first));
            assert_eq!(got.len(), 2 * (LINKS + 1));
            // the coordinates of held particles are out of both solves
            for at in [0, 1, 2, 3, 18, 19] {
                assert!(got[at].is_zero() && want[at] == 0.0);
            }
            let scale = want.iter().fold(0.0f64, |m, v| m.max(v.abs()));
            assert!(scale > 0.0);
            for (g, w) in got.iter().zip(&want) {
                // f64 through an elimination of 42 rows: nine digits of the largest step
                assert!(
                    (g.to_f64() - w).abs() <= 1e-9 * scale,
                    "seed {seed}: {} against {w} (largest {scale})",
                    g.to_f64()
                );
                compared += 1;
            }
            largest = largest.max(scale);
        }
        assert_eq!(compared, 8 * 2 * (LINKS + 1));
        assert!(largest > 0.0);
    }

    #[test]
    fn the_right_side_is_the_merits_slope_by_differences() {
        let mut compared = 0;
        for seed in 1..=4u64 {
            let (chain, anchor, first) = state(seed);
            let per = Fix128::ONE / fx(H);
            let rate = chain.config.relaxation / fx(H);
            let rows = chain.rows(fx(H)).expect("rows");
            let (_, right) = chain.system(&rows, per, rate, &anchor, &first);
            let merit = |chain: &ThickChain| {
                let rows = chain.rows(fx(H)).expect("rows");
                chain
                    .merit(&rows, per, rate, &anchor, &first, &[], Fix128::ZERO)
                    .0
                    .to_f64()
            };
            let largest = right.iter().fold(0.0f64, |m, v| m.max(v.to_f64().abs()));
            assert!(largest > 0.0);
            for i in 0..=LINKS {
                for axis in 0..2 {
                    let step = 1.0e-7;
                    let (mut up, mut down) = (chain.clone(), chain.clone());
                    up.x[i][axis] = up.x[i][axis] + fx(step);
                    down.x[i][axis] = down.x[i][axis] - fx(step);
                    let slope = (merit(&up) - merit(&down)) / (2.0 * step);
                    let got = right[2 * i + axis].to_f64();
                    if chain.inv_mass[i].is_zero() {
                        assert!(got == 0.0);
                        continue;
                    }
                    // central differences over 1e-7 m: the third slopes leave 1e-6 of the largest
                    assert!(
                        (got + slope).abs() <= 1e-6 * largest,
                        "seed {seed} particle {i} axis {axis}: {got} against {}",
                        -slope
                    );
                    compared += 1;
                }
            }
        }
        assert_eq!(compared, 4 * 2 * (LINKS + 1 - 3));
    }

    /// a clamped chain of 12 links of 1000 Pa bent to an arc of `radius`
    fn arc(radius: f64) -> (ThickChain, Vec<P2>) {
        arc_of(12, 1000.0, 0.0, radius)
    }

    /// a clamped chain of `links` links of the shear modulus `shear` and the retardation
    /// time `tau`, bent to an arc of `radius` over its first twelve links and straight on
    fn arc_of(links: usize, shear: f64, tau: f64, radius: f64) -> (ThickChain, Vec<P2>) {
        let cfg = ThickChainConfig {
            substeps: 1,
            iterations: 1,
            gravity: [Fix128::ZERO, Fix128::ZERO],
            stretch: ThickChainStretch::NeoHookean { shear: fx(shear) },
            drag: Fix128::ZERO,
            friction: Fix128::ZERO,
            min_radius: fx(0.01),
            splits: 0,
            relaxation: fx(tau),
            fit: ThickChainFit::Disc,
            reach: Fix128::ONE,
        };
        let rest: Vec<P2> = (0..=links)
            .map(|i| [fx(0.01 * i as f64), Fix128::ZERO])
            .collect();
        let mut chain = ThickChain::new(cfg, &rest, fx(0.02), fx(1000.0))
            .expect("a chain")
            .bending(ThickChainBend::Section)
            .expect("the law");
        chain.pin(0);
        chain.pin(1);
        let mut at = vec![[0.0f64, 0.0], [0.01, 0.0]];
        let mut angle = 0.0f64;
        for i in 2..=links {
            if i <= 12 {
                angle += 0.01 / radius;
            }
            let last = at[at.len() - 1];
            at.push([last[0] + 0.01 * angle.cos(), last[1] + 0.01 * angle.sin()]);
        }
        let places: Vec<P2> = at.iter().map(|p| [fx(p[0]), fx(p[1])]).collect();
        for (i, p) in places.iter().enumerate() {
            chain.set_position(i, *p);
        }
        (chain, places)
    }

    #[test]
    fn a_step_none_of_whose_parts_lowers_the_merit_is_not_taken_and_is_counted() {
        // a = κ r0 / λ is 0.95 on the arc of 21.4 mm; over a substep of 1/61440 s the masses
        // outweigh the constraints, so the step is nearly the way to where the inertia points
        let h = fx(1.0 / 61440.0);
        let (mut chain, places) = arc(0.0214);
        let first: Vec<Fix128> = chain
            .rows(h)
            .expect("rows")
            .iter()
            .map(|r| r.value)
            .collect();
        // inertia towards an arc three times as curved: a sixteenth of the way is past the wall
        let (_, folded) = arc(0.0214 / 3.0);
        chain.together(h, &folded, &first, None).expect("a pass");
        assert_eq!((chain.bend_stalled, chain.bend_halved), (1, 0));
        assert!(
            chain.x == places,
            "a pass that takes no part leaves the chain where it was"
        );
        // inertia towards an arc a little more curved (a = 0.97): the whole step is taken
        let (_, near) = arc(0.021);
        chain.together(h, &near, &first, None).expect("a pass");
        assert_eq!((chain.bend_stalled, chain.bend_halved), (1, 0));
        assert!(chain.x != places);
        // towards an arc that the whole step would fold but its half would not (a to 1.08 and 1.01)
        let (mut chain, places) = arc(0.0214);
        let (_, past) = arc(0.0188);
        chain.together(h, &past, &first, None).expect("a pass");
        assert_eq!(chain.bend_stalled, 0);
        assert!(
            chain.bend_halved >= 1,
            "a part shorter than the whole was taken"
        );
        assert!(chain.x != places);
    }

    /// the passes of one substep of `h` from `chain` at rest, each from where the last left
    /// it: what each took (its halvings and whether only to the merit's resolution; None
    /// for none), with the search of every part run beside the one that ends at the part
    /// taken, and what `seen` is given of the pass (the chain before, the chain after, the
    /// two merits' rounding)
    fn passes(
        chain: &mut ThickChain,
        h: f64,
        count: usize,
        mut seen: impl FnMut(&ThickChain, &ThickChain, Option<(u32, bool)>, f64),
    ) -> Vec<Option<(u32, bool)>> {
        let h = fx(h);
        let (per, rate) = (Fix128::ONE / h, chain.config.relaxation / h);
        let anchor = chain.x.clone();
        let first: Vec<Fix128> = chain
            .rows(h)
            .expect("rows")
            .iter()
            .map(|r| r.value)
            .collect();
        let mut took = Vec::new();
        for pass in 0..count {
            let rows = chain.rows(h).expect("rows");
            let (band, right) = chain.system(&rows, per, rate, &anchor, &first);
            let step = solve_band(&band, &right).expect("positive definite");
            let before = chain.clone();
            let mut every = chain.clone();
            let got = chain.take_part(h, &anchor, &first, &rows, &[], None, &right, &step, false);
            let all = every.take_part(h, &anchor, &first, &rows, &[], None, &right, &step, true);
            assert_eq!(got, all, "pass {pass}: the part taken");
            assert!(chain.x == every.x, "pass {pass}: the chain after it");
            let fine = before
                .merit(&rows, per, rate, &anchor, &first, &[], Fix128::ZERO)
                .1
                + chain
                    .merit(
                        &chain.rows(h).expect("rows"),
                        per,
                        rate,
                        &anchor,
                        &first,
                        &[],
                        Fix128::ZERO,
                    )
                    .1;
            seen(&before, chain, got, fine.to_f64());
            took.push(got);
        }
        took
    }

    #[test]
    fn the_search_that_ends_at_the_part_taken_takes_what_the_search_of_every_part_takes() {
        let (mut whole, mut halved, mut resolved) = (0, 0, 0);
        for (shear, tau, h) in [
            (6667.0, 0.0, 1.0 / 960.0),
            (6667.0, 0.05, 1.0 / 960.0),
            (1000.0, 0.0, 1.0 / 1920.0),
        ] {
            let (mut chain, _) = arc_of(12, shear, tau, 0.0235);
            for got in passes(&mut chain, h, 40, |_, _, _, _| ()) {
                match got {
                    Some((0, false)) => whole += 1,
                    Some((_, false)) => halved += 1,
                    Some((_, true)) => resolved += 1,
                    None => panic!("a pass took no part"),
                }
            }
        }
        // every kind of pass was among the 120 compared
        assert!(
            whole > 0 && halved > 0 && resolved > 0,
            "{whole} whole, {halved} halved, {resolved} to the resolution"
        );
    }

    /// the merit of [`ThickChain::merit`] from the particles' places in f64, by the law's
    /// statement (apart from the rows of the library)
    fn merit_in_f64(
        chain: &ThickChain,
        anchor: &[P2],
        first: &[f64],
        h: f64,
        shear: f64,
        tau: f64,
    ) -> f64 {
        let x: Vec<[f64; 2]> = chain
            .x
            .iter()
            .map(|p| [p[0].to_f64(), p[1].to_f64()])
            .collect();
        let (l0, r0) = (0.01f64, 0.02f64);
        let area = 2.0 * r0 * l0;
        let rate = tau / h;
        let mut sum = 0.0;
        for i in 0..x.len() {
            if chain.inv_mass[i].is_zero() {
                continue;
            }
            let mass = 1.0 / chain.inv_mass[i].to_f64();
            for axis in 0..2 {
                sum += mass * ((x[i][axis] - anchor[i][axis].to_f64()) / h).powi(2) / 2.0;
            }
        }
        let links = x.len() - 1;
        let d: Vec<[f64; 2]> = (0..links)
            .map(|k| [x[k + 1][0] - x[k][0], x[k + 1][1] - x[k][1]])
            .collect();
        let len: Vec<f64> = d.iter().map(|v| v[0].hypot(v[1])).collect();
        for at in 0..2 * links - 1 {
            let (value, stiff, free) = if at % 2 == 0 {
                let k = at / 2;
                let ratio = len[k] / l0;
                (
                    ratio - 1.0 / ratio,
                    shear * area,
                    !(chain.inv_mass[k].is_zero() && chain.inv_mass[k + 1].is_zero()),
                )
            } else {
                let j = at / 2 + 1;
                let cross = d[j - 1][0] * d[j][1] - d[j - 1][1] * d[j][0];
                let open = len[j - 1] * len[j] + d[j - 1][0] * d[j][0] + d[j - 1][1] * d[j][1];
                let kappa = 2.0 * (cross / open) / ((len[j - 1] + len[j]) / 2.0);
                let mut total = 0.0;
                for l in [len[j - 1], len[j]] {
                    let back = l0 / l;
                    let a = kappa * r0 * back;
                    let g = if a.abs() < 1.0e-3 {
                        1.0 / 3.0 + a * a / 5.0
                    } else {
                        (a.atanh() / a - 1.0) / (a * a)
                    };
                    total += area / 2.0 * r0 * r0 * (1.0 + back.powi(4) * g);
                }
                let free = !(chain.inv_mass[j - 1].is_zero()
                    && chain.inv_mass[j].is_zero()
                    && chain.inv_mass[j + 1].is_zero());
                (kappa * total.sqrt(), shear, free)
            };
            if free {
                sum += stiff * (value * value + rate * (value - first[at]).powi(2)) / 2.0;
            }
        }
        sum
    }

    #[test]
    fn at_the_minimum_a_pass_takes_a_part_and_none_taken_to_the_resolution_raises_the_merit_beyond_it(
    ) {
        let mut resolved = 0;
        for links in [12usize, 48] {
            for shear in [1000.0f64, 10_000.0] {
                for tau in [0.0f64, 0.05] {
                    let h = 1.0 / 960.0;
                    let (mut chain, _) = arc_of(links, shear, tau, 0.0235);
                    let anchor = chain.x.clone();
                    let first: Vec<f64> = chain
                        .rows(fx(h))
                        .expect("rows")
                        .iter()
                        .map(|r| r.value.to_f64())
                        .collect();
                    let took = passes(&mut chain, h, 32, |before, after, got, fine| {
                        if let Some((_, true)) = got {
                            let rise = merit_in_f64(after, &anchor, &first, h, shear, tau)
                                - merit_in_f64(before, &anchor, &first, h, shear, tau);
                            // (f64 holds the merit itself to 1e-15 of it)
                            let merit = merit_in_f64(after, &anchor, &first, h, shear, tau);
                            assert!(
                                rise <= fine + 4.0e-15 * merit,
                                "{links} links, {shear} Pa, tau {tau}: a part taken to the resolution raised the merit by {rise:e}, its rounding is {fine:e}"
                            );
                        }
                    });
                    assert!(
                        took.iter().all(Option::is_some),
                        "{links} links, {shear} Pa, tau {tau}: {took:?}"
                    );
                    resolved += took.iter().filter(|t| matches!(t, Some((_, true)))).count();
                }
            }
        }
        assert!(
            resolved > 0,
            "no pass was taken to the resolution: nothing compared"
        );
    }

    #[test]
    fn a_step_up_the_merit_is_not_taken_to_the_resolution_however_small() {
        let h = fx(1.0 / 960.0);
        let (per, rate) = (Fix128::ONE / h, Fix128::ZERO);
        let (mut chain, places) = arc_of(12, 6667.0, 0.0, 0.0235);
        let anchor = chain.x.clone();
        let first: Vec<Fix128> = chain
            .rows(h)
            .expect("rows")
            .iter()
            .map(|r| r.value)
            .collect();
        let rows = chain.rows(h).expect("rows");
        let (_, right) = chain.system(&rows, per, rate, &anchor, &first);
        let largest = right.iter().fold(0.0f64, |m, v| m.max(v.to_f64().abs()));
        // 1e-13 m at the most along the merit's slope: up it, then down it. Either way the
        // merit moves by less than its rounding (the slope is of the order of 100 per metre)
        let up: Vec<Fix128> = right
            .iter()
            .map(|v| fx(-v.to_f64() / largest * 1.0e-13))
            .collect();
        let down: Vec<Fix128> = right
            .iter()
            .map(|v| fx(v.to_f64() / largest * 1.0e-13))
            .collect();
        assert_eq!(
            chain.take_part(h, &anchor, &first, &rows, &[], None, &right, &up, false),
            None
        );
        assert!(chain.x == places, "the chain is left where it was");
        let took = chain.take_part(h, &anchor, &first, &rows, &[], None, &right, &down, false);
        assert!(took.is_some(), "the same step down the merit is taken");
        assert!(chain.x != places);
    }

    #[test]
    fn a_system_that_is_not_positive_definite_is_refused() {
        let one = Fix128::ONE;
        let mut band = vec![[Fix128::ZERO; BAND + 1]; 3];
        for row in &mut band {
            row[0] = one;
        }
        let right = vec![one; 3];
        assert!(solve_band(&band, &right).is_some());
        // 1 2; 2 1 has a negative pivot
        band[1][1] = one + one;
        assert!(solve_band(&band, &right).is_none());
        band[1][1] = Fix128::ZERO;
        band[2][0] = Fix128::ZERO;
        assert!(solve_band(&band, &right).is_none());
    }
}

#[cfg(test)]
mod wall_rows_oracle {
    //! The walls' own system of a pass against elimination in f64, its edge cases (a row the
    //! others hold, a wall that would pull, a multiplier of exactly zero), and where a
    //! substep between walls ends against the price the merit puts on a shortfall: the
    //! price only judges the parts of a step, so the end does not depend on it.
    #![allow(
        clippy::float_arithmetic,
        clippy::cast_precision_loss,
        clippy::cast_possible_truncation,
        clippy::needless_range_loop,
        reason = "the scene is laid out and the results compared in f64"
    )]
    use super::{
        hold_walls, largest_exponent_field, rows_to_add, solve_rows, solve_walls, wall_turns,
        Fix128, HeldRows, Lean, ThickChain, ThickChainBend, ThickChainConfig, ThickChainError,
        ThickChainFit, ThickChainStretch, WallsHeld, BAND, P2, WALL_PASSES, WALL_PRICE,
    };
    use crate::sdf_collider::SdfField;

    const LINKS: usize = 12;
    const LINK: f64 = 0.01;
    const RADIUS: f64 = 0.02;

    fn fx(v: f64) -> Fix128 {
        Fix128::from_f64(v)
    }

    /// no slack on any of up to five rows
    const NONE: [Fix128; 5] = [Fix128::ZERO; 5];

    fn to(rows: &[Vec<f64>]) -> Vec<Vec<Fix128>> {
        rows.iter()
            .map(|r| r.iter().map(|&v| fx(v)).collect())
            .collect()
    }

    fn of(values: &[Fix128]) -> Vec<f64> {
        values.iter().map(|v| v.to_f64()).collect()
    }

    #[test]
    fn the_walls_system_is_solved_over_the_rows_kept() {
        // oracle: the system multiplied back. S = [[4, 1, 0.5], [1, 3, 0.25], [0.5, 0.25, 2]],
        // weights (0.5, 1.25, 2) give b = (4.25, 4.75, 4.5625); over rows 0 and 2 only,
        // (0.5, ·, 2) give b = (3, ·, 4.25)
        let s = to(&[
            vec![4.0, 1.0, 0.5],
            vec![1.0, 3.0, 0.25],
            vec![0.5, 0.25, 2.0],
        ]);
        let all = of(&solve_walls(
            &s,
            &[fx(4.25), fx(4.75), fx(4.5625)],
            &[true, true, true],
        ));
        for (got, want) in all.iter().zip([0.5, 1.25, 2.0]) {
            assert!((got - want).abs() < 1.0e-15, "{all:?}");
        }
        let two = of(&solve_walls(
            &s,
            &[fx(3.0), fx(99.0), fx(4.25)],
            &[true, false, true],
        ));
        assert!(
            (two[0] - 0.5).abs() < 1.0e-15 && (two[2] - 2.0).abs() < 1.0e-15,
            "{two:?}"
        );
        assert_eq!(two[1], 0.0, "a row not kept has no weight");
    }

    #[test]
    fn a_row_the_others_already_hold_is_passed_over() {
        // two samples of one link at a flat wall with a third between them: the third row is
        // half the sum of the other two. Its weight is zero and the others solve the system
        let s = to(&[
            vec![2.0, 0.0, 1.0],
            vec![0.0, 2.0, 1.0],
            vec![1.0, 1.0, 1.0],
        ]);
        let got = of(&solve_walls(
            &s,
            &[fx(1.0), fx(3.0), fx(2.0)],
            &[true, true, true],
        ));
        assert!(
            (got[0] - 0.5).abs() < 1.0e-15 && (got[1] - 1.5).abs() < 1.0e-15,
            "{got:?}"
        );
        assert_eq!(got[2], 0.0);
        // the same constraint twice to all but a little: S = [[2, 2], [2, 2 + e]],
        // b = (2, 2 + e / 2), so the second row's pivot is e. Solved in full the two share the
        // press, (1/2, 1/2); with the second passed over the first takes it, (1, 0). The rule
        // is a pivot at or below 2⁻²⁴ of its entry: at 2⁻²⁰ of it (e = 2⁻¹⁹) the row is
        // kept, at 2⁻³⁰ (e = 2⁻²⁹) and at the arithmetic's rounding (what a third sample of
        // a link at a flat wall is, e = 2⁻⁴⁰) it is passed over
        for (bits, want) in [(19u32, [0.5, 0.5]), (29, [1.0, 0.0]), (40, [1.0, 0.0])] {
            let e = 1.0 / (1u64 << bits) as f64;
            let s = to(&[vec![2.0, 2.0], vec![2.0, 2.0 + e]]);
            let got = of(&solve_walls(
                &s,
                &[fx(2.0), fx(2.0 + e / 2.0)],
                &[true, true],
            ));
            assert_eq!(got, want.to_vec(), "e = 2^-{bits}");
        }
    }

    #[test]
    fn a_wall_that_would_pull_has_no_multiplier() {
        // S = [[2, 1], [1, 2]], b = (3, 0): held together the weights are (2, −1), the second
        // pulls; the first alone is 3 / 2 and leaves the second 3/2 clear
        let s = to(&[vec![2.0, 1.0], vec![1.0, 2.0]]);
        let wanted = [fx(3.0), fx(0.0)];
        let together = of(&solve_walls(&s, &wanted, &[true, true]));
        assert!((together[0] - 2.0).abs() < 1.0e-15 && (together[1] + 1.0).abs() < 1.0e-15);
        let (held, settled) = hold_walls(&s, &wanted, &NONE, wall_turns(2));
        let got = of(&held);
        assert_eq!(settled, WallsHeld::Found);
        assert!((got[0] - 1.5).abs() < 1.0e-15, "{got:?}");
        assert_eq!(got[1], 0.0);
        // of two that would pull together one may press alone:
        // S = [[2, −1], [−1, 2]], b = (−3, 1): together (−5/3, −1/3); the second alone, 1/2
        let s = to(&[vec![2.0, -1.0], vec![-1.0, 2.0]]);
        let got = of(&hold_walls(&s, &[fx(-3.0), fx(1.0)], &NONE, wall_turns(2)).0);
        assert_eq!(got[0], 0.0);
        assert!((got[1] - 0.5).abs() < 1.0e-15, "{got:?}");
    }

    /// The walls' system of the pass that was refused: per row, the eight entries of its
    /// row of the matrix, then what is wanted of it, then its slack (each `hi`, `lo`).
    const DEPENDENT_ROWS: [[(i64, u64); 10]; 8] = [
        [
            (0, 20955412205288),
            (0, 18575814282337),
            (0, 16196216359387),
            (0, 13816618436436),
            (0, 11437020513486),
            (0, 9057479452202),
            (0, 6677824667585),
            (0, 4298226744634),
            (0, 1120120555029370),
            (0, 2199023255553),
        ],
        [
            (0, 18575814282337),
            (0, 16705917999675),
            (0, 14836021717011),
            (0, 12966125434347),
            (0, 11096229151684),
            (0, 9226391744334),
            (0, 7356436586357),
            (0, 5486540303694),
            (0, 1121386554769404),
            (0, 2199023255553),
        ],
        [
            (0, 16196216359387),
            (0, 14836021717011),
            (0, 13475827074635),
            (0, 12115632432258),
            (0, 10755437789882),
            (0, 9395304036465),
            (0, 8035048505131),
            (0, 6674853862754),
            (0, 1122652554509439),
            (0, 2199023255553),
        ],
        [
            (0, 13816618436436),
            (0, 12966125434347),
            (0, 12115632432258),
            (0, 11265139430170),
            (0, 10414646428081),
            (0, 9564216328596),
            (0, 8713660423902),
            (0, 7863167421812),
            (0, 1123918554249474),
            (0, 2199023255553),
        ],
        [
            (0, 11437020513486),
            (0, 11096229151684),
            (0, 10755437789882),
            (0, 10414646428081),
            (0, 10073855066278),
            (0, 9733128620726),
            (0, 9392272342674),
            (0, 9051480980872),
            (0, 1125184553989508),
            (0, 2199023255553),
        ],
        [
            (0, 9057479452202),
            (0, 9226391744334),
            (0, 9395304036465),
            (0, 9564216328596),
            (0, 9733128620726),
            (0, 9902107843551),
            (0, 10070953204988),
            (0, 10239865497119),
            (0, 1127007902939498),
            (0, 2199023255553),
        ],
        [
            (0, 6677824667585),
            (0, 7356436586357),
            (0, 8035048505131),
            (0, 8713660423902),
            (0, 9392272342674),
            (0, 10070953204988),
            (0, 10749496180218),
            (0, 11428108098990),
            (0, 1128266309283464),
            (0, 2199023255553),
        ],
        [
            (0, 4298226744634),
            (0, 5486540303694),
            (0, 6674853862754),
            (0, 7863167421812),
            (0, 9051480980872),
            (0, 10239865497119),
            (0, 11428108098990),
            (0, 12616421658052),
            (0, 1129532309023500),
            (0, 2199023255553),
        ],
    ];

    /// Eight rows that are one link's eight samples at one flat wall: the matrix has rank
    /// two (a link has two ends), so many sets of rows hold the link, and a set must be
    /// found. The numbers are the walls' system of a pass of a recorded substep (a free
    /// chain of 20 links hanging in a rise, its lowest link at the rise's wall), bit for
    /// bit.
    ///
    /// oracle: the conditions themselves, checked here on what comes back: no multiplier
    /// below zero, and no row left short by more than its slack (`matrix μ − wanted ≥
    /// −slack`), a row with a multiplier ending within its slack of its wall. That such
    /// multipliers exist is known apart from the search: of the 256 sets of rows, tried
    /// one by one in exact rationals with the same elimination, 31 meet the conditions
    /// (14 pairs, 13 triples, 4 of four rows; rows 0 and 5 are one such pair).
    #[test]
    fn a_set_is_found_for_eight_rows_that_are_one_link_at_one_wall() {
        let number = |(hi, lo): (i64, u64)| Fix128 { hi, lo };
        let matrix: Vec<Vec<Fix128>> = DEPENDENT_ROWS
            .iter()
            .map(|row| row[..8].iter().map(|&v| number(v)).collect())
            .collect();
        let wanted: Vec<Fix128> = DEPENDENT_ROWS.iter().map(|row| number(row[8])).collect();
        let slack: Vec<Fix128> = DEPENDENT_ROWS.iter().map(|row| number(row[9])).collect();
        // the system is the one described: symmetric, every row short at the start
        // (wanted above its slack), one slack for all
        for i in 0..8 {
            for j in 0..8 {
                assert_eq!(matrix[i][j], matrix[j][i], "entry {i} {j}");
            }
            assert!(wanted[i] > slack[i], "row {i}");
            assert_eq!(slack[i], slack[0]);
        }
        let (weights, found) = hold_walls(&matrix, &wanted, &slack, wall_turns(8));
        assert_eq!(found, WallsHeld::Found, "{:?}", of(&weights));
        let mut pressed = 0;
        for i in 0..8 {
            assert!(
                weights[i] >= Fix128::ZERO,
                "row {i} pulls: {:?}",
                of(&weights)
            );
            let mut left = -wanted[i];
            for j in 0..8 {
                left = left + matrix[i][j] * weights[j];
            }
            assert!(
                left >= -slack[i],
                "row {i} is left {:e} short (slack {:e})",
                left.to_f64(),
                slack[i].to_f64()
            );
            if weights[i] > Fix128::ZERO {
                pressed += 1;
                assert!(
                    left <= slack[i],
                    "row {i} presses and is left {:e} off its wall",
                    left.to_f64()
                );
            }
        }
        // a link is held by two rows at least (its two ends' worth)
        assert!(pressed >= 2, "{pressed} rows press");
    }

    #[test]
    fn the_rows_held_are_the_one_set_with_no_pull_and_no_row_left_short() {
        // oracle: every subset of rows tried in f64 by elimination; for a positive matrix one
        // subset alone has no negative multiplier on it and no row left short off it.
        // Matrices AᵀA + 1 of 2 to 5 rows from a fixed sequence of small integers over 8
        let mut seed = 12_345u64;
        let mut next = move || {
            seed = seed
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            ((seed >> 33) % 33) as f64 / 8.0 - 2.0
        };
        let mut let_go = 0;
        let mut held_again_cases = 0;
        for case in 0..60 {
            let m = 2 + case % 4;
            let a: Vec<Vec<f64>> = (0..m).map(|_| (0..m).map(|_| next()).collect()).collect();
            let mut s = vec![vec![0.0f64; m]; m];
            for i in 0..m {
                for j in 0..m {
                    s[i][j] = (0..m).map(|k| a[k][i] * a[k][j]).sum::<f64>()
                        + f64::from(u8::from(i == j));
                }
            }
            let b: Vec<f64> = (0..m).map(|_| next()).collect();
            // the reference: the subset that passes
            let mut want: Option<Vec<f64>> = None;
            for mask in 0u32..(1 << m) {
                let rows: Vec<usize> = (0..m).filter(|i| mask >> i & 1 == 1).collect();
                let mut aug: Vec<Vec<f64>> = rows
                    .iter()
                    .map(|&i| {
                        let mut row: Vec<f64> = rows.iter().map(|&j| s[i][j]).collect();
                        row.push(b[i]);
                        row
                    })
                    .collect();
                let n = rows.len();
                for k in 0..n {
                    for i in k + 1..n {
                        let share = aug[i][k] / aug[k][k];
                        for j in k..=n {
                            aug[i][j] -= share * aug[k][j];
                        }
                    }
                }
                let mut part = vec![0.0f64; n];
                for k in (0..n).rev() {
                    let mut sum = aug[k][n];
                    for j in k + 1..n {
                        sum -= aug[k][j] * part[j];
                    }
                    part[k] = sum / aug[k][k];
                }
                let mut mu = vec![0.0f64; m];
                for (&i, &v) in rows.iter().zip(&part) {
                    mu[i] = v;
                }
                let fits = (0..m).all(|i| {
                    let left: f64 = (0..m).map(|j| s[i][j] * mu[j]).sum::<f64>() - b[i];
                    mu[i] >= -1.0e-12 && left >= -1.0e-9
                });
                if fits {
                    // (a multiplier of exactly zero passes held and let go: the same answer)
                    if let Some(first) = &want {
                        for (a, b) in first.iter().zip(&mu) {
                            assert!((a - b).abs() < 1.0e-9, "case {case}: two answers pass");
                        }
                    }
                    want = Some(mu);
                }
            }
            let want = want.expect("one set passes");
            let wanted: Vec<Fix128> = b.iter().map(|&v| fx(v)).collect();
            let (held, settled) = hold_walls(&to(&s), &wanted, &NONE, wall_turns(m));
            assert!(
                settled == WallsHeld::Found,
                "case {case}: no set found in {} turns",
                wall_turns(m)
            );
            let got = of(&held);
            for (g, w) in got.iter().zip(&want) {
                assert!(
                    (g - w).abs() < 1.0e-9,
                    "case {case}: {got:?} against {want:?}"
                );
            }
            let_go += usize::from(want.contains(&0.0));
            // (a set the first letting-go alone does not reach: taken without holding again)
            let first = of(&solve_walls(&to(&s), &wanted, &vec![true; m]));
            held_again_cases += usize::from(
                first
                    .iter()
                    .zip(&want)
                    .any(|(f, w)| *f < 0.0 && *w > 1.0e-9),
            );
        }
        assert!(let_go >= 20, "{let_go} cases with a row let go");
        assert!(
            held_again_cases >= 3,
            "{held_again_cases} cases where a row that first pulls is held in the end"
        );
    }

    #[test]
    fn a_multiplier_of_exactly_zero_stays_held_at_zero() {
        // a sample on its wall with nothing pressing it: b = 0 for it, and its weight is
        // exactly zero (not negative: it is not let go, and the other row is unchanged)
        let s = to(&[vec![2.0, 0.0], vec![0.0, 4.0]]);
        let (got, settled) = hold_walls(&s, &[fx(0.0), fx(2.0)], &NONE, wall_turns(2));
        assert!(settled == WallsHeld::Found && got[0].is_zero());
        assert_eq!(got[1].to_f64(), 0.5);
        let (none, settled) = hold_walls(&s, &[fx(0.0), fx(0.0)], &NONE, wall_turns(2));
        assert!(settled == WallsHeld::Found && none.iter().all(|w| w.is_zero()));
        assert_eq!(
            hold_walls(&[], &[], &NONE, wall_turns(0)),
            (Vec::new(), WallsHeld::Found)
        );
    }

    #[test]
    fn a_row_with_no_multiplier_and_nothing_left_at_once_is_settled_either_way() {
        // S = [[2, 1], [1, 2]], b = (2, 1): the first row alone gives the multiplier 1 and
        // leaves the second at 1·1 − 1 = 0 exactly: the second is on its wall with no press.
        // Held or let go it has the multiplier zero, and the set is found
        let s = to(&[vec![2.0, 1.0], vec![1.0, 2.0]]);
        let (got, settled) = hold_walls(&s, &[fx(2.0), fx(1.0)], &NONE, wall_turns(2));
        assert_eq!(settled, WallsHeld::Found);
        assert_eq!(of(&got), vec![1.0, 0.0]);
    }

    #[test]
    fn two_rows_that_are_one_constraint_share_one_multiplier() {
        // the same constraint twice (two samples at one point of a flat wall): the matrix has
        // no inverse and the multipliers are only fixed in their sum, 2 μ = 2. One row takes
        // it, the other is passed over; and where the constraint would pull both are zero
        let s = to(&[vec![2.0, 2.0], vec![2.0, 2.0]]);
        let (got, settled) = hold_walls(&s, &[fx(2.0), fx(2.0)], &NONE, wall_turns(2));
        assert_eq!(settled, WallsHeld::Found);
        let got = of(&got);
        assert!(
            got.iter().all(|w| *w >= 0.0) && (got[0] + got[1] - 1.0).abs() < 1.0e-15,
            "{got:?}"
        );
        let (pulled, settled) = hold_walls(&s, &[fx(-1.0), fx(-1.0)], &NONE, wall_turns(2));
        assert!(
            settled == WallsHeld::Found && pulled.iter().all(|w| w.is_zero()),
            "{:?}",
            of(&pulled)
        );
        // three rows, the third the first again, with a second that presses too:
        // 2 a + b = 3, a + 3 b = 4 with a the first and third together: a = 1, b = 1
        let s = to(&[
            vec![2.0, 1.0, 2.0],
            vec![1.0, 3.0, 1.0],
            vec![2.0, 1.0, 2.0],
        ]);
        let (got, settled) = hold_walls(&s, &[fx(3.0), fx(4.0), fx(3.0)], &NONE, wall_turns(3));
        assert_eq!(settled, WallsHeld::Found);
        let got = of(&got);
        assert!(
            (got[0] + got[2] - 1.0).abs() < 1.0e-15 && (got[1] - 1.0).abs() < 1.0e-15,
            "{got:?}"
        );
    }

    #[test]
    fn a_row_the_first_held_leaves_short_is_held_with_it() {
        // S = [[10, 2, 2], [2, 13, −2], [2, −2, 2]], b = (4, −3, 1). All three together would
        // have the second and the third pull. The first alone, 4 / 10, leaves the third at
        // 2 · 0.4 − 1 = −1/5: short. The first and the third are (3/8, 1/8), which leave the
        // second at 3/4 − 1/4 + 3 > 0: the set (worked in fractions apart)
        let s = to(&[
            vec![10.0, 2.0, 2.0],
            vec![2.0, 13.0, -2.0],
            vec![2.0, -2.0, 2.0],
        ]);
        let wanted = [fx(4.0), fx(-3.0), fx(1.0)];
        let (got, settled) = hold_walls(&s, &wanted, &NONE, wall_turns(3));
        assert_eq!(settled, WallsHeld::Found);
        assert_eq!(of(&got), vec![0.375, 0.0, 0.125]);
        // short by less than the constraint's value is known to, the row is not held: with a
        // slack of 1/4 on the third the answer is the first alone, and with 1/8 it is held
        let (loose, settled) = hold_walls(
            &s,
            &wanted,
            &[Fix128::ZERO, Fix128::ZERO, fx(0.25)],
            wall_turns(3),
        );
        assert_eq!(settled, WallsHeld::Found);
        let loose = of(&loose);
        assert!(
            (loose[0] - 0.4).abs() < 1.0e-15 && loose[1] == 0.0 && loose[2] == 0.0,
            "{loose:?}"
        );
        let (tight, _) = hold_walls(
            &s,
            &wanted,
            &[Fix128::ZERO, Fix128::ZERO, fx(0.125)],
            wall_turns(3),
        );
        assert_eq!(of(&tight), vec![0.375, 0.0, 0.125]);
    }

    /// Whether some set of rows meets the conditions, by trying every set in f64 with the
    /// same elimination (a pivot below 2⁻²⁴ of its entry passed over): `Some(true)` when a
    /// set meets them with `margin` to spare on nothing (its multipliers ≥ 0 and every row
    /// left ≥ −slack, each to 1e-12), `Some(false)` when every set misses one of them by
    /// more than `margin`, `None` when the nearest is within `margin` of the line.
    fn some_set_meets_the_conditions(s: &[Vec<f64>], b: &[f64], slack: f64) -> Option<bool> {
        let m = b.len();
        let margin = 1.0e-9;
        let mut nearest = f64::NEG_INFINITY;
        for mask in 0u32..(1 << m) {
            let rows: Vec<usize> = (0..m).filter(|i| mask >> i & 1 == 1).collect();
            let n = rows.len();
            let mut a: Vec<Vec<f64>> = rows
                .iter()
                .map(|&i| rows.iter().map(|&j| s[i][j]).collect())
                .collect();
            let mut w: Vec<f64> = rows.iter().map(|&i| b[i]).collect();
            let mut used = vec![true; n];
            for k in 0..n {
                if a[k][k] <= s[rows[k]][rows[k]] / 16_777_216.0 {
                    used[k] = false;
                    continue;
                }
                for i in k + 1..n {
                    let share = a[i][k] / a[k][k];
                    for j in k..n {
                        a[i][j] -= share * a[k][j];
                    }
                    w[i] -= share * w[k];
                }
            }
            let mut mu = vec![0.0f64; m];
            for k in (0..n).rev() {
                if used[k] {
                    let mut sum = w[k];
                    for j in k + 1..n {
                        sum -= a[k][j] * mu[rows[j]];
                    }
                    mu[rows[k]] = sum / a[k][k];
                }
            }
            // how far inside the conditions this set is (negative: outside)
            let mut inside = f64::INFINITY;
            for i in 0..m {
                inside = inside.min(mu[i]);
                let left: f64 = (0..m).map(|j| s[i][j] * mu[j]).sum::<f64>() - b[i];
                inside = inside.min(left + slack);
            }
            nearest = nearest.max(inside);
        }
        if nearest >= -1.0e-12 {
            Some(true)
        } else if nearest < -margin {
            Some(false)
        } else {
            None
        }
    }

    /// The search against every set of rows, on a fixed sequence of systems of 2 to 6 rows
    /// from small integers over 4: positive ones with any right side, and ones of lower
    /// rank (rows that are sums of others) whose right sides disagree with their rank by
    /// up to 8 × 2⁻¹⁸ against a slack of 2⁻²⁰.
    ///
    /// oracle: [`some_set_meets_the_conditions`] (every set tried in f64) says whether
    /// multipliers exist; the search must find them exactly then (and what it returns is
    /// checked against the conditions here, not against the reference's numbers), and say
    /// that none exist exactly when none do. It never runs out of solves.
    #[test]
    fn the_search_finds_multipliers_exactly_when_some_set_of_rows_has_them() {
        let mut seed = 20_261_201u64;
        let mut next = move |span: u64| {
            seed = seed
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (seed >> 33) % span
        };
        let slack = 1.0 / 1_048_576.0;
        let (mut found, mut none, mut lower_rank_found, mut near) = (0, 0, 0, 0);
        let mut most = 0;
        for case in 0..600 {
            let m = 2 + next(5) as usize;
            let positive = case % 2 == 0;
            let rank = if positive {
                m
            } else {
                1 + next(m as u64 - 1) as usize
            };
            let g: Vec<Vec<f64>> = (0..m)
                .map(|_| (0..rank).map(|_| next(17) as f64 / 4.0 - 2.0).collect())
                .collect();
            let mut s = vec![vec![0.0f64; m]; m];
            for i in 0..m {
                for j in 0..m {
                    s[i][j] = (0..rank).map(|k| g[i][k] * g[j][k]).sum::<f64>()
                        + if positive && i == j { 0.125 } else { 0.0 };
                }
            }
            if (0..m).any(|i| s[i][i] == 0.0) {
                continue;
            }
            let y: Vec<f64> = (0..rank).map(|_| next(17) as f64 / 4.0 - 2.0).collect();
            let b: Vec<f64> = (0..m)
                .map(|i| {
                    let own: f64 = (0..rank).map(|k| g[i][k] * y[k]).sum();
                    if positive {
                        own + next(17) as f64 / 4.0 - 2.0
                    } else {
                        own + (next(17) as f64 - 8.0) / 262_144.0
                    }
                })
                .collect();
            let Some(exists) = some_set_meets_the_conditions(&s, &b, slack) else {
                near += 1;
                continue;
            };
            let wanted: Vec<Fix128> = b.iter().map(|&v| fx(v)).collect();
            let slacks = vec![fx(slack); m];
            let turns = wall_turns(m);
            let (weights, how) = hold_walls(&to(&s), &wanted, &slacks, turns);
            assert_ne!(how, WallsHeld::OutOfTurns, "case {case}: {turns} solves");
            assert_eq!(
                how == WallsHeld::Found,
                exists,
                "case {case} ({m} rows of rank {rank}): {how:?}, {:?}",
                of(&weights)
            );
            let mu = of(&weights);
            assert!(mu.iter().all(|&v| v >= 0.0), "case {case}: {mu:?}");
            if exists {
                for i in 0..m {
                    let left: f64 = (0..m).map(|j| s[i][j] * mu[j]).sum::<f64>() - b[i];
                    assert!(
                        left >= -slack - 1.0e-12,
                        "case {case}: row {i} left {left:e}"
                    );
                    assert!(
                        mu[i] == 0.0 || left.abs() <= slack + 1.0e-12,
                        "case {case}: row {i} presses {:e} and is left {left:e}",
                        mu[i]
                    );
                }
                found += 1;
                lower_rank_found += usize::from(!positive);
                most = most.max(mu.iter().filter(|&&v| v > 0.0).count());
            } else {
                none += 1;
            }
        }
        println!(
            "[every set] found {found} ({lower_rank_found} of lower rank), none exist {none}, near the line {near}, most rows pressed {most}"
        );
        // as measured (the sequence is fixed): both outcomes are well represented
        assert!(
            found >= 300 && lower_rank_found >= 100 && none >= 50,
            "{found} {none}"
        );
        assert!(near <= 20, "{near} systems too near the line to say");
    }

    /// The elimination the search keeps and extends gives, bit for bit, what eliminating
    /// the same rows from nothing gives, through any sequence of rows held and let go.
    ///
    /// oracle: [`solve_rows`] (the rows' part of the matrix eliminated from nothing by
    /// [`solve_walls`]) after every step of a fixed sequence: systems of 3 to 8 rows from
    /// small integers over 4, positive and of lower rank (so rows are passed over), 12
    /// steps each of holding a row not held or letting go one of those held (the first,
    /// one in the middle or the last), and two right sides.
    #[test]
    fn the_kept_elimination_is_the_elimination_from_nothing_bit_for_bit() {
        let mut seed = 987_654_321u64;
        let mut next = move |span: u64| {
            seed = seed
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (seed >> 33) % span
        };
        let (mut compared, mut let_go, mut passed_over) = (0, 0, 0);
        for case in 0..200 {
            let m = 3 + next(6) as usize;
            let rank = if case % 2 == 0 {
                m
            } else {
                1 + next(m as u64 - 1) as usize
            };
            let g: Vec<Vec<f64>> = (0..m)
                .map(|_| (0..rank).map(|_| next(17) as f64 / 4.0 - 2.0).collect())
                .collect();
            let mut s = vec![vec![0.0f64; m]; m];
            for i in 0..m {
                for j in 0..m {
                    s[i][j] = (0..rank).map(|k| g[i][k] * g[j][k]).sum::<f64>()
                        + if case % 2 == 0 && i == j { 0.125 } else { 0.0 };
                }
            }
            if (0..m).any(|i| s[i][i] == 0.0) {
                continue;
            }
            let matrix = to(&s);
            let rights: Vec<Vec<Fix128>> = (0..2)
                .map(|_| (0..m).map(|_| fx(next(17) as f64 / 4.0 - 2.0)).collect())
                .collect();
            let mut kept = HeldRows::new(&matrix);
            // the rows held, kept here apart from the elimination's own list
            let mut held: Vec<usize> = Vec::new();
            for _ in 0..12 {
                let free: Vec<usize> = (0..m).filter(|i| !held.contains(i)).collect();
                if held.is_empty() || (!free.is_empty() && next(3) > 0) {
                    let row = free[next(free.len() as u64) as usize];
                    kept.push(row);
                    held.push(row);
                } else {
                    let place = match next(3) {
                        0 => 0,
                        1 => held.len() / 2,
                        _ => held.len() - 1,
                    };
                    kept.remove(place);
                    held.remove(place);
                    let_go += 1;
                }
                assert_eq!(kept.rows, held, "case {case}");
                passed_over += kept.used.iter().filter(|u| !**u).count();
                for right in &rights {
                    assert_eq!(
                        kept.solve(right),
                        solve_rows(&matrix, right, &held),
                        "case {case}: rows {held:?}"
                    );
                    compared += 1;
                }
            }
        }
        // as measured (the sequence is fixed): rows are let go and rows are passed over
        assert!(compared >= 4000, "{compared} solutions compared");
        assert!(
            let_go >= 300 && passed_over >= 300,
            "{let_go} {passed_over}"
        );
    }

    #[test]
    fn a_search_out_of_solves_says_so_and_is_not_taken_for_found() {
        // S = [[2, −1], [−1, 2]], b = (1, 1): the first row is held (1/2), which leaves the
        // second short (−3/2); both together are (1, 1). Two solves. With fewer the answer
        // says so, and its multipliers do not pull
        let s = to(&[vec![2.0, -1.0], vec![-1.0, 2.0]]);
        let wanted = [fx(1.0), fx(1.0)];
        for turns in 0..2 {
            let (got, how) = hold_walls(&s, &wanted, &NONE, turns);
            assert_eq!(how, WallsHeld::OutOfTurns, "{turns} solve(s)");
            assert!(got.iter().all(|w| *w >= Fix128::ZERO));
        }
        let (got, how) = hold_walls(&s, &wanted, &NONE, 2);
        assert_eq!(how, WallsHeld::Found);
        assert_eq!(of(&got), vec![1.0, 1.0]);
        assert!(wall_turns(2) >= 2 && wall_turns(5) >= 5);
        // and where a held row is let go on the way: S = [[1, 0, 0], [0, 2, 1], [0, 1, 1]],
        // b = (1/4, 1, 1). The second row is held (1/2), which leaves the third short
        // (−1/2); the two together are (0, 1): the second's multiplier reaches zero, it is
        // let go and the third solved alone (1); then the first (1/4). Four solves, the
        // third of them after the row let go
        let s = to(&[
            vec![1.0, 0.0, 0.0],
            vec![0.0, 2.0, 1.0],
            vec![0.0, 1.0, 1.0],
        ]);
        let wanted = [fx(0.25), fx(1.0), fx(1.0)];
        for turns in 0..4 {
            let (got, how) = hold_walls(&s, &wanted, &NONE, turns);
            assert_eq!(how, WallsHeld::OutOfTurns, "{turns} solve(s)");
            assert!(got.iter().all(|w| *w >= Fix128::ZERO));
        }
        let (got, how) = hold_walls(&s, &wanted, &NONE, 4);
        assert_eq!(how, WallsHeld::Found);
        assert_eq!(of(&got), vec![0.25, 0.0, 1.0]);
    }

    #[test]
    fn rows_that_ask_for_what_no_push_gives_are_said_to_have_no_multipliers() {
        // two walls face to face on one coordinate (slopes 1 and −1), each short by 1:
        // S = [[1, −1], [−1, 1]], b = (1, 1). Holding the first (1) leaves the second short
        // by 2; the second is the first's own row turned round, and along the direction
        // that leaves both as they are (both multipliers up alike) none falls: nothing
        // bounds the push. Tried every way: none alone, either alone and both together
        // (one equation, 0 = 2) meet the conditions
        let s = to(&[vec![1.0, -1.0], vec![-1.0, 1.0]]);
        let (got, how) = hold_walls(&s, &[fx(1.0), fx(1.0)], &NONE, wall_turns(2));
        assert_eq!(how, WallsHeld::NoPush);
        assert!(got.iter().all(|w| *w >= Fix128::ZERO));
        // the same two walls with room between them (short by 1 and by −1: the second is
        // 1 clear) are held by the first alone
        let (got, how) = hold_walls(&s, &[fx(1.0), fx(-1.0)], &NONE, wall_turns(2));
        assert_eq!(how, WallsHeld::Found);
        assert_eq!(of(&got), vec![1.0, 0.0]);
    }

    #[test]
    fn a_short_row_the_held_rows_already_hold_takes_the_place_of_one_of_them() {
        // three rows of slopes (1, 0), (0, 1) and their sum (1, 1): S = [[1, 0, 1],
        // [0, 1, 1], [1, 1, 2]], b = (2, 1, 5/2) (the third's value disagrees with the sum
        // of the others' by 1/2). The search holds the third (5/4), then the first with it
        // (3/2 and 1/2), which leaves the second short by 1/2; the second is the difference
        // of the two held. Along the direction that leaves every row as it is the third's
        // multiplier falls to zero at 1/2: the second takes its place, and the first and
        // second are (2, 1), which leaves the third 1/2 clear.
        // oracle: worked by hand above; the answer is the one point meeting the conditions
        // (the first two rows are independent and both must press: b₀, b₁ > 0)
        let s = to(&[
            vec![1.0, 0.0, 1.0],
            vec![0.0, 1.0, 1.0],
            vec![1.0, 1.0, 2.0],
        ]);
        let (got, how) = hold_walls(&s, &[fx(2.0), fx(1.0), fx(2.5)], &NONE, wall_turns(3));
        assert_eq!(how, WallsHeld::Found);
        assert_eq!(of(&got), vec![2.0, 1.0, 0.0]);
    }

    /// the half-plane `n · (p − q) ≥ 0` is free
    struct FlatWall {
        n: [f32; 2],
        q: [f32; 2],
    }

    impl SdfField for FlatWall {
        fn distance(&self, x: f32, y: f32, _z: f32) -> f32 {
            self.n[0] * (x - self.q[0]) + self.n[1] * (y - self.q[1])
        }

        fn normal(&self, _x: f32, _y: f32, _z: f32) -> (f32, f32, f32) {
            (self.n[0], self.n[1], 0.0)
        }
    }

    /// an arc of twelve links at rest with a flat wall 1 mm into its end's disc, `passes`
    /// passes a substep; each link is turned from the last by the angle whose cosine and
    /// sine are `turn` (a rational cosine: no library function lays the scene out)
    fn laid(turn: (f64, f64), passes: u32) -> (ThickChain, FlatWall) {
        let mut at = vec![[0.0f64, 0.0], [LINK, 0.0]];
        let mut dir = [1.0f64, 0.0];
        for _ in 2..=LINKS {
            dir = [
                turn.0 * dir[0] - turn.1 * dir[1],
                turn.1 * dir[0] + turn.0 * dir[1],
            ];
            let last = at[at.len() - 1];
            at.push([last[0] + LINK * dir[0], last[1] + LINK * dir[1]]);
        }
        // towards the arc's centre at its end: the last link's direction turned a quarter
        let n = [(-dir[1]) as f32, dir[0] as f32];
        let end = at[LINKS];
        let wall = FlatWall {
            n,
            q: [
                (end[0] - f64::from(n[0]) * (RADIUS - 1.0e-3)) as f32,
                (end[1] - f64::from(n[1]) * (RADIUS - 1.0e-3)) as f32,
            ],
        };
        let config = ThickChainConfig {
            substeps: 1,
            iterations: passes,
            gravity: [Fix128::ZERO, Fix128::ZERO],
            stretch: ThickChainStretch::NeoHookean { shear: fx(6667.0) },
            drag: Fix128::ZERO,
            friction: Fix128::ZERO,
            min_radius: fx(0.01),
            splits: 0,
            relaxation: Fix128::ZERO,
            fit: ThickChainFit::Disc,
            reach: Fix128::ONE,
        };
        let rest: Vec<[Fix128; 2]> = (0..=LINKS)
            .map(|i| [Fix128::from_ratio(i as i64, 100), Fix128::ZERO])
            .collect();
        let mut chain = ThickChain::new(config, &rest, fx(RADIUS), fx(1000.0))
            .expect("a chain")
            .bending(ThickChainBend::Section)
            .expect("the law");
        chain.pin(0);
        chain.pin(1);
        for (i, p) in at.iter().enumerate() {
            chain.set_position(i, [fx(p[0]), fx(p[1])]);
        }
        (chain, wall)
    }

    /// (the particles' coordinates, the wall's press on the last two links, the passes
    /// stalled) after one substep of 1/960 s of [`laid`], the shortfall priced at `price`
    /// times the largest multiplier
    fn after(turn: (f64, f64), price: i64, passes: u32) -> (Vec<f64>, f64, u64) {
        let (mut chain, wall) = laid(turn, passes);
        chain.wall_price = price;
        chain
            .step_in(Fix128::from_ratio(1, 960), &wall, &[])
            .expect("a substep between the walls");
        let press = chain.wall_force(LINKS - 1).to_f64() + chain.wall_force(LINKS - 2).to_f64();
        let x = chain
            .positions()
            .iter()
            .flat_map(|p| [p[0].to_f64(), p[1].to_f64()])
            .collect();
        (x, press, chain.bend_stalled())
    }

    /// Where a pass between walls ends is a solution of the walls' conditions to the first
    /// order, not only a step that leaves no sample short: on the recorded state of a chain
    /// whose head link stands at a wall (`tests/analytic_thick_chain_wall_corner.rs`), with
    /// rows added to the system in whole rounds, every pass of the substep ends with no
    /// multiplier below zero (a wall presses, it does not pull: a row added that would
    /// pull gets none from [`hold_walls`]), no sample without a multiplier left short by more
    /// than its value is known to, and every sample with a multiplier left on its wall.
    #[test]
    fn between_walls_a_pass_ends_with_presses_that_do_not_pull_and_no_sample_left_short() {
        use crate::sdf_collider::DistanceSdfQuery;
        const STATE: &[u8] =
            include_bytes!("../tests/fixtures/thick_chain_head_at_a_wall_corner.bin");
        const DRIVE: &[u8] =
            include_bytes!("../tests/fixtures/thick_chain_head_at_a_wall_corner.drive.bin");
        let number = |at: usize| {
            let mut hi = [0u8; 8];
            let mut lo = [0u8; 8];
            hi.copy_from_slice(&DRIVE[at..at + 8]);
            lo.copy_from_slice(&DRIVE[at + 8..at + 16]);
            Fix128 {
                hi: i64::from_le_bytes(hi),
                lo: u64::from_le_bytes(lo),
            }
        };
        let drive: Vec<P2> = (0..DRIVE.len() / 32)
            .map(|i| [number(32 * i), number(32 * i + 16)])
            .collect();
        let h = Fix128::from_ratio(1, 960);
        // a row with a multiplier ends on its wall to what the solve resolves: 2⁻⁴⁸ m
        // (3.6·10⁻¹⁵; measured 2.3·10⁻¹⁷ at most between the floor and the wall)
        let on_the_wall = Fix128::from_ratio(1, 1 << 48);
        let mut scenes = 0;
        // the most rows pressed in a pass, as measured: 13 between the floor and the wall
        // (the head link's samples at the wall and the middle links' on the floor), 4 at
        // the wall alone
        for (with_floor, rows) in [(true, 13), (false, 4)] {
            let walls = DistanceSdfQuery::new(move |x: f32, y: f32, _z: f32| {
                if with_floor {
                    (y - 0.11).min(0.49 - x)
                } else {
                    0.49 - x
                }
            });
            let mut chain = ThickChain::from_snapshot(STATE).expect("the recorded state");
            WALL_PASSES.with(|p| p.borrow_mut().clear());
            chain.step_in(h, &walls, &drive).expect("a substep");
            let passes = WALL_PASSES.with(|p| p.borrow().clone());
            // the substep's four passes at least (more when it was taken in halves)
            assert!(passes.len() >= 4, "{} passes", passes.len());
            let most = passes.iter().map(|p| p.0).max().unwrap_or(0);
            assert!(most >= rows, "at most {most} rows pressed in a pass");
            for (n, (pressed, least, shortest, furthest)) in passes.iter().enumerate() {
                assert!(
                    *least >= Fix128::ZERO,
                    "pass {n}: a wall pulls with {:e}",
                    least.to_f64()
                );
                assert!(
                    *shortest >= Fix128::ZERO,
                    "pass {n}: a sample without a multiplier is left {:e} m short",
                    shortest.to_f64()
                );
                assert!(
                    *furthest <= on_the_wall,
                    "pass {n}: one of {pressed} pressed samples is left {:e} m off its wall",
                    furthest.to_f64()
                );
            }
            let furthest = passes.iter().map(|p| p.3.to_f64()).fold(0.0f64, f64::max);
            println!(
                "[wall passes] floor {with_floor}: {} passes, at most {most} rows pressed, furthest {furthest:e} m",
                passes.len()
            );
            scenes += 1;
        }
        assert_eq!(scenes, 2);
    }

    /// two flat walls: the distance to the nearer, and its normal
    struct TwoWalls(FlatWall, FlatWall);

    impl SdfField for TwoWalls {
        fn distance(&self, x: f32, y: f32, z: f32) -> f32 {
            self.0.distance(x, y, z).min(self.1.distance(x, y, z))
        }

        fn normal(&self, x: f32, y: f32, z: f32) -> (f32, f32, f32) {
            if self.0.distance(x, y, z) <= self.1.distance(x, y, z) {
                self.0.normal(x, y, z)
            } else {
                self.1.normal(x, y, z)
            }
        }
    }

    /// three particles at rest on a line that climbs 4 in 3 (a 3-4-5 triangle: no library
    /// function lays it out), a wall 1 mm into the top disc from the right, and a floor
    /// `gap` under the bottom disc (`None`: no floor); the first `pinned` particles fixed
    fn climbing(gap: Option<f64>, pinned: usize) -> (ThickChain, TwoWalls) {
        let at: Vec<[f64; 2]> = (0..3)
            .map(|i| [0.006 * f64::from(i), 0.008 * f64::from(i)])
            .collect();
        let wall = FlatWall {
            n: [-1.0, 0.0],
            q: [(at[2][0] + RADIUS - 1.0e-3) as f32, 0.0],
        };
        let floor = FlatWall {
            n: [0.0, 1.0],
            // with no floor: one too far below to be within reach
            q: [0.0, (-RADIUS - gap.unwrap_or(1.0)) as f32],
        };
        let config = ThickChainConfig {
            substeps: 1,
            iterations: 4,
            gravity: [Fix128::ZERO, Fix128::ZERO],
            stretch: ThickChainStretch::NeoHookean { shear: fx(6667.0) },
            drag: Fix128::ZERO,
            friction: Fix128::ZERO,
            min_radius: fx(0.01),
            splits: 0,
            relaxation: Fix128::ZERO,
            fit: ThickChainFit::Disc,
            reach: Fix128::ONE,
        };
        let rest: Vec<[Fix128; 2]> = (0..3)
            .map(|i| [Fix128::from_ratio(i, 100), Fix128::ZERO])
            .collect();
        let mut chain = ThickChain::new(config, &rest, fx(RADIUS), fx(1000.0))
            .expect("a chain")
            .bending(ThickChainBend::Section)
            .expect("the law");
        for i in 0..pinned {
            chain.pin(i);
        }
        for (i, p) in at.iter().enumerate() {
            chain.set_position(i, [fx(p[0]), fx(p[1])]);
        }
        (chain, TwoWalls(wall, floor))
    }

    /// a step under `0.0015 ≤ x ≤ 0.0085` whose top is `y ≥ floor`, and a block over
    /// `0.0115 ≤ x ≤ 0.0185` whose under side is `y ≤ under`; nothing elsewhere (1 m)
    struct StepAndBlock {
        floor: f32,
        under: f32,
    }

    impl StepAndBlock {
        fn over_the_step(x: f32) -> bool {
            (0.0015..=0.0085).contains(&x)
        }

        fn under_the_block(x: f32) -> bool {
            (0.0115..=0.0185).contains(&x)
        }
    }

    impl SdfField for StepAndBlock {
        fn distance(&self, x: f32, y: f32, _z: f32) -> f32 {
            if Self::over_the_step(x) {
                y - self.floor
            } else if Self::under_the_block(x) {
                self.under - y
            } else {
                1.0
            }
        }

        fn normal(&self, x: f32, _y: f32, _z: f32) -> (f32, f32, f32) {
            if Self::under_the_block(x) {
                (0.0, -1.0, 0.0)
            } else {
                (0.0, 1.0, 0.0)
            }
        }
    }

    /// three particles at rest on the line `y = 0` (10 mm apart, radius 20 mm), the first
    /// and the last fixed, with a step under the middle 7 mm of the first link whose top
    /// is 1 mm into the discs, and a block over the middle 7 mm of the second link whose
    /// under side is `into` into them from above (negative: clear of them)
    fn held_at_both_ends_under_a_block(into: f64) -> (ThickChain, StepAndBlock) {
        let config = ThickChainConfig {
            substeps: 1,
            iterations: 4,
            gravity: [Fix128::ZERO, Fix128::ZERO],
            stretch: ThickChainStretch::NeoHookean { shear: fx(6667.0) },
            drag: Fix128::ZERO,
            friction: Fix128::ZERO,
            min_radius: fx(0.01),
            splits: 0,
            relaxation: Fix128::ZERO,
            fit: ThickChainFit::Disc,
            reach: Fix128::ONE,
        };
        let rest: Vec<[Fix128; 2]> = (0..3)
            .map(|i| [Fix128::from_ratio(i, 100), Fix128::ZERO])
            .collect();
        let mut chain = ThickChain::new(config, &rest, fx(RADIUS), fx(1000.0))
            .expect("a chain")
            .bending(ThickChainBend::Section)
            .expect("the law");
        chain.pin(0);
        chain.pin(2);
        let field = StepAndBlock {
            floor: (-RADIUS + 1.0e-3) as f32,
            under: (RADIUS - into) as f32,
        };
        (chain, field)
    }

    /// Walls that ask of the chain what no push gives are refused by their own kind of
    /// refusal. Two links at rest in a line, the chain's two ends fixed: the middle of the
    /// first link lies on a step 1 mm into it, the middle of the second under a block
    /// 1.5 mm into it from above.
    /// A link gives way to a wall by moving off it or by stretching (stretched it is
    /// thinner), and the one free particle is all that can move: the sample a third along
    /// the first link is lifted by a third of the particle's rise and thinned by its move
    /// to the right; the sample a third from the far end of the second link is lowered by
    /// a third of the particle's fall and thinned by its move to the left. The two ask
    /// for opposite moves of the one particle, each more than nothing, and no push of the
    /// two walls gives both.
    ///
    /// oracle: the argument above (the two samples' slopes over the free particle's
    /// coordinates are each other's opposites, and both are short); with the block 1.5 mm
    /// clear instead, the step alone is met and the substep is taken. (A step under the
    /// fixed ends as well would be refused too, and rightly: the sample at a fixed end
    /// gives way only by its own link's thinning, and the two ends' links ask opposite
    /// moves of the free particle.)
    #[test]
    fn walls_that_ask_opposite_moves_of_one_particle_are_refused_as_pinched() {
        let h = Fix128::from_ratio(1, 960);
        let (mut chain, field) = held_at_both_ends_under_a_block(1.5e-3);
        let before = chain.state_digest();
        let refused = chain.step_in(h, &field, &[]);
        assert_eq!(refused, Err(ThickChainError::Pinched { link: 0 }));
        assert_eq!(
            chain.state_digest(),
            before,
            "a refused substep moved the chain"
        );
        let (mut chain, field) = held_at_both_ends_under_a_block(-1.5e-3);
        chain.step_in(h, &field, &[]).expect("the step alone");
        assert_eq!(chain.walls_unsettled(), 0);
    }

    /// A wall's push can leave a sample short of another wall that the step without walls
    /// would not: the samples within reach are read against the step the walls already
    /// held give, round after round, not against the step without walls. A chain climbs
    /// to a wall its top disc is 1 mm into, at rest and with nothing else acting on it,
    /// so the step without walls is no step at all, and a floor 10 µm under its bottom
    /// disc is short of nothing by it. The wall's push moves the bottom link all the
    /// same: with the floor there, the floor's row is added (two rows pressed in the
    /// first pass, the floor pressing on the bottom link, which nothing presses on
    /// without the floor), and every pass ends as a solution of both walls' conditions.
    #[test]
    fn a_sample_a_walls_push_would_leave_short_of_another_wall_gets_its_row() {
        let h = Fix128::from_ratio(1, 960);
        let (mut alone, wall) = climbing(None, 0);
        WALL_PASSES.with(|p| p.borrow_mut().clear());
        alone.step_in(h, &wall, &[]).expect("a substep at the wall");
        let rows = WALL_PASSES.with(|p| p.borrow().iter().map(|q| q.0).collect::<Vec<_>>());
        assert_eq!(rows, [1, 1, 1, 1], "the wall alone is one row a pass");
        assert_eq!(alone.wall_force(0), Fix128::ZERO);
        let (mut chain, walls) = climbing(Some(1.0e-5), 0);
        WALL_PASSES.with(|p| p.borrow_mut().clear());
        chain
            .step_in(h, &walls, &[])
            .expect("a substep between the two");
        let passes = WALL_PASSES.with(|p| p.borrow().clone());
        let rows: Vec<usize> = passes.iter().map(|q| q.0).collect();
        assert_eq!(
            rows,
            [2, 2, 2, 2],
            "the wall and the floor are pressed in every pass"
        );
        let on_the_wall = Fix128::from_ratio(1, 1 << 48);
        for (n, (_, least, shortest, furthest)) in passes.iter().enumerate() {
            assert!(*least >= Fix128::ZERO, "pass {n}: a wall pulls");
            assert!(
                *shortest >= Fix128::ZERO,
                "pass {n}: a sample without a multiplier is left {:e} m short",
                shortest.to_f64()
            );
            assert!(
                *furthest <= on_the_wall,
                "pass {n}: a pressed sample is off its wall"
            );
        }
        assert!(
            chain.wall_force(0) > Fix128::ZERO,
            "the floor presses on the bottom link"
        );
    }

    /// A link with both its ends fixed has no row in the walls' system, however short of
    /// a wall it is: nothing can move it, so its row would ask for what no step gives.
    /// The same chain with its two lower particles fixed and the floor 1 mm *into* the
    /// bottom disc takes the substep it takes with no floor at all, to the byte.
    #[test]
    fn a_link_with_both_ends_fixed_and_short_of_a_wall_does_not_change_the_substep() {
        let h = Fix128::from_ratio(1, 960);
        let (mut chain, walls) = climbing(Some(-1.0e-3), 2);
        let before = chain.positions().to_vec();
        WALL_PASSES.with(|p| p.borrow_mut().clear());
        chain
            .step_in(h, &walls, &[])
            .expect("a substep with a fixed link short of the floor");
        let rows = WALL_PASSES.with(|p| p.borrow().iter().map(|q| q.0).collect::<Vec<_>>());
        assert_eq!(rows, [1, 1, 1, 1], "the wall is the one row of every pass");
        assert_eq!(chain.walls_unsettled(), 0);
        assert_eq!(chain.positions()[0], before[0]);
        assert_eq!(chain.positions()[1], before[1]);
        assert_ne!(chain.positions()[2], before[2]);
        let (mut free_of_it, wall) = climbing(None, 2);
        free_of_it
            .step_in(h, &wall, &[])
            .expect("a substep at the wall");
        assert_eq!(chain.snapshot(), free_of_it.snapshot());
    }

    /// The rows a step leaves short are added the shortest first, and of two equally short
    /// the one with the lower sample index first, whatever order they are met in; one short
    /// by no more than its slack, at its slack exactly, or not short has no row.
    #[test]
    fn rows_are_added_the_shortest_first_and_by_index_among_equals() {
        let u = |n: i64| Fix128::from_ratio(n, 1 << 20);
        let slack = u(1);
        let met = [
            (5, u(-3), slack),
            (2, u(-3), slack),
            (9, u(-7), slack),
            (1, u(-1), slack),
            (4, u(1), slack),
            (7, u(0), slack),
            (3, u(-2), u(2)),
            (8, u(-2), slack),
        ];
        assert_eq!(rows_to_add(&met), vec![9, 2, 5, 8]);
        // the order the samples are met in does not change the order they are added in
        let mut turned = met;
        turned.reverse();
        assert_eq!(rows_to_add(&turned), vec![9, 2, 5, 8]);
        turned.swap(0, 3);
        assert_eq!(rows_to_add(&turned), vec![9, 2, 5, 8]);
        assert!(rows_to_add(&[]).is_empty());
        assert!(rows_to_add(&[(0, u(-1), slack), (6, u(4), slack)]).is_empty());
    }

    #[test]
    fn the_largest_of_three_magnitudes_is_told_by_the_largest_exponent_field() {
        // the biased exponent field of an f32 (bits 23..31): 127 for 1, 0 for a zero or a
        // subnormal, 255 for an infinity or a NaN. The largest magnitude has the largest
        // field, whatever the signs and the fractions
        let field = |v: f32| (v.to_bits() >> 23) & 0xff;
        assert_eq!((field(1.0), field(0.0), field(-0.0)), (127, 0, 0));
        assert_eq!(largest_exponent_field(0.0, -0.0, 0.0), 0);
        let subnormal = f32::from_bits(1);
        assert_eq!(largest_exponent_field(subnormal, 0.0, -subnormal), 0);
        assert_eq!(largest_exponent_field(f32::MIN_POSITIVE, subnormal, 0.0), 1);
        // mixed signs: the sign bit is not part of the field
        assert_eq!(largest_exponent_field(-8.0, 0.5, 3.0), 130);
        assert_eq!(largest_exponent_field(0.5, -8.0, -3.0), 130);
        assert_eq!(largest_exponent_field(-3.0, 0.5, -8.0), 130);
        // one exponent, three fractions: the field is the same for all
        assert_eq!(largest_exponent_field(1.0, 1.5, -1.999_999_9), 127);
        // against the f32 the line used to compare: the field of the largest magnitude, over
        // values of every size the chain's coordinates and a distance take
        let sizes = [0.0f32, 1.0e-30, 3.0e-5, 0.004, 0.02, 0.75, 1.0, 13.0, 4.0e9];
        let mut compared = 0;
        for &a in &sizes {
            for &b in &sizes {
                for &c in &sizes {
                    for signs in 0..8u32 {
                        let s = |v: f32, bit: u32| if (signs >> bit) & 1 == 1 { -v } else { v };
                        let (a, b, c) = (s(a, 0), s(b, 1), s(c, 2));
                        let mut most = a.abs();
                        for v in [b.abs(), c.abs()] {
                            if v > most {
                                most = v;
                            }
                        }
                        assert_eq!(largest_exponent_field(a, b, c), field(most), "{a} {b} {c}");
                        compared += 1;
                    }
                }
            }
        }
        assert_eq!(compared, 9 * 9 * 9 * 8);
    }

    struct Told(f32);

    impl SdfField for Told {
        fn distance(&self, _x: f32, _y: f32, _z: f32) -> f32 {
            self.0
        }

        fn normal(&self, _x: f32, _y: f32, _z: f32) -> (f32, f32, f32) {
            (0.0, 1.0, 0.0)
        }
    }

    #[test]
    fn a_distance_that_is_not_a_number_is_refused_before_its_exponent_is_read() {
        // an infinity's or a NaN's field is 255: read as an exponent it would give the
        // widest rounding there is. The constraint refuses such a distance first, naming the
        // link; the chain's own coordinates are fixed-point numbers, finite as an f32 always
        let turn = (199.0f64 / 200.0, 0.099_874_921_777_190_9);
        let (chain, wall) = laid(turn, 16);
        let lean = Lean {
            link: LINKS - 1,
            t: Fix128::ONE,
            held: Fix128::ZERO,
        };
        // the rounding is 2^(e + 43) units of 2⁻⁶⁴ (four last places of an f32 of exponent
        // e), held to 2^62 at most. A distance of 1024 = 2^10 is the largest of the three
        // (the scene's coordinates are under 1): 2^53. A distance of 3·2^30 has e = 31: 2^62
        let fine_of = |told: f32| chain.wall_gap(&lean, &Told(told)).expect("finite").1;
        assert_eq!(fine_of(1024.0), Fix128::from_int(1i64 << 53));
        assert_eq!(fine_of(-1024.0), Fix128::from_int(1i64 << 53));
        assert_eq!(fine_of(2047.0), Fix128::from_int(1i64 << 53));
        assert_eq!(fine_of(2048.0), Fix128::from_int(1i64 << 54));
        assert_eq!(fine_of(3_221_225_472.0), Fix128::from_int(1i64 << 62));
        // a distance smaller than the coordinates: the larger coordinate's exponent, found
        // here by halving and doubling
        let end = chain.x[LINKS];
        let (px, py) = (end[0].to_f32().abs(), end[1].to_f32().abs());
        let mut most = if px > py { px } else { py };
        assert!(most > 0.0 && most < 1.0, "{most}");
        let mut e = 0i64;
        while most < 1.0 {
            most *= 2.0;
            e -= 1;
        }
        assert_eq!(fine_of(1.0e-6), Fix128::from_int(1i64 << (e + 43)));
        let (_, fine) = chain.wall_gap(&lean, &wall).expect("a finite distance");
        assert_eq!(
            fine,
            Fix128::from_int(1i64 << (e + 43)),
            "the wall is nearer than the end is far"
        );
        for told in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let refused = chain.wall_gap(&lean, &Told(told));
            assert!(
                matches!(refused, Err(ThickChainError::Field { link }) if link == LINKS - 1),
                "{told}: {refused:?}"
            );
        }
        assert_eq!(largest_exponent_field(f32::INFINITY, 1.0, 1.0), 255);
        // the largest coordinate a fixed-point number holds is finite as an f32
        assert!(Fix128::from_int(i64::MAX).to_f32().is_finite());
        assert!(Fix128::from_int(i64::MIN).to_f32().is_finite());
    }

    #[test]
    fn a_substep_whose_walls_are_not_settled_is_refused_and_leaves_the_chain() {
        // with no turn allowed to find the set of the walls' rows, the first pass that holds
        // a wall's constraint is not settled: the substep is refused naming a link the wall
        // is held on, and the chain is as it was, to the last bit. With the turns the
        // library allows the same substep is taken
        let turn = (199.0f64 / 200.0, 0.099_874_921_777_190_9);
        let (mut chain, wall) = laid(turn, 16);
        let before = chain.state_digest();
        chain.wall_turns_most = 0;
        let refused = chain.step_in(Fix128::from_ratio(1, 960), &wall, &[]);
        assert!(
            matches!(refused, Err(ThickChainError::WallsUnsettled { link }) if link >= LINKS - 3),
            "{refused:?}"
        );
        assert_eq!(
            chain.state_digest(),
            before,
            "a refused substep moved the chain"
        );
        assert_eq!(
            chain.walls_unsettled(),
            0,
            "the refused copy's count is not the chain's"
        );
        chain.wall_turns_most = usize::MAX;
        chain
            .step_in(Fix128::from_ratio(1, 960), &wall, &[])
            .expect("the substep with the turns the library allows");
        assert_ne!(chain.state_digest(), before);
        assert_eq!(chain.walls_unsettled(), 0);
    }

    #[test]
    fn a_pass_that_can_take_no_part_of_its_step_with_a_wall_held_is_refused() {
        // a price below zero pays for a shortfall, so no part of a step that closes one
        // lowers the merit: the pass takes no step with a wall's constraint held, and the
        // substep is refused naming a link the wall is held on, the chain as it was
        let turn = (199.0f64 / 200.0, 0.099_874_921_777_190_9);
        let (mut chain, wall) = laid(turn, 16);
        let before = chain.state_digest();
        chain.wall_price = -1;
        let refused = chain.step_in(Fix128::from_ratio(1, 960), &wall, &[]);
        assert!(
            matches!(refused, Err(ThickChainError::WallsUnsettled { link }) if link >= LINKS - 3),
            "{refused:?}"
        );
        assert_eq!(
            chain.state_digest(),
            before,
            "a refused substep moved the chain"
        );
    }

    #[test]
    fn the_second_slope_the_matrix_takes_of_a_wall_is_the_link_thinning_as_it_stretches() {
        // oracle: r = A / (2 l), so −μ C = μ r + … has in the link's length the second slope
        // μ r″ = μ A / l³ = 2 μ r / l² (checked here by differences of r over l), and the
        // length's slopes in the link's two particles are −u and u. The matrix gains
        // 2 μ r / l² · u uᵀ on each particle and its negative between them, and nothing else
        let turn = (199.0f64 / 200.0, 0.099_874_921_777_190_9);
        let (chain, _) = laid(turn, 16);
        let k = LINKS - 1;
        let mu = 250.0f64;
        let leans = [Lean {
            link: k,
            t: Fix128::ONE,
            held: fx(mu),
        }];
        let mut band = vec![[Fix128::ZERO; BAND + 1]; 2 * (LINKS + 1)];
        chain
            .wall_curve(&mut band, &leans)
            .expect("the link has a length");
        let (a, b) = (chain.positions()[k], chain.positions()[k + 1]);
        let d = [(b[0] - a[0]).to_f64(), (b[1] - a[1]).to_f64()];
        let l = (d[0] * d[0] + d[1] * d[1]).sqrt();
        let u = [d[0] / l, d[1] / l];
        let area = 2.0 * RADIUS * LINK;
        let r = |l: f64| area / (2.0 * l);
        let second = (r(l + 1.0e-5) - 2.0 * r(l) + r(l - 1.0e-5)) / 1.0e-10;
        assert!(
            (second - 2.0 * r(l) / (l * l)).abs() < 1.0e-3 * second,
            "{second}"
        );
        let stiff = mu * 2.0 * r(l) / (l * l);
        let entry = |at: usize, to: usize| band[at][at - to].to_f64();
        let mut read = 0;
        for at in 0..band.len() {
            for back in 0..=BAND.min(at) {
                let to = at - back;
                let (i, j) = (at / 2, to / 2);
                let want = if i == j && (i == k || i == k + 1) {
                    stiff * u[at % 2] * u[to % 2]
                } else if i == k + 1 && j == k {
                    -stiff * u[at % 2] * u[to % 2]
                } else {
                    0.0
                };
                assert!(
                    (entry(at, to) - want).abs() <= 1.0e-9 * stiff,
                    "entry {at}, {to}: {} against {want}",
                    entry(at, to)
                );
                read += usize::from(want != 0.0);
            }
        }
        assert_eq!(read, 10, "three entries a particle and four between them");
        // a sample with no multiplier adds nothing
        let none = [Lean {
            link: k,
            t: Fix128::ONE,
            held: Fix128::ZERO,
        }];
        let mut empty = vec![[Fix128::ZERO; BAND + 1]; 2 * (LINKS + 1)];
        chain.wall_curve(&mut empty, &none).expect("no link read");
        assert!(empty.iter().flatten().all(|e| e.is_zero()));
    }

    #[test]
    fn where_a_substep_between_walls_ends_does_not_depend_on_the_shortfalls_price() {
        assert_eq!(
            WALL_PRICE, 2,
            "the price the library runs with is the least of the three"
        );
        let mut worst = (0.0f64, 0.0f64);
        // a turn of 0.100 rad a link (an arc of radius 0.1 m) and of 0.199 rad (0.05 m)
        for turn in [
            (199.0f64 / 200.0, 0.099_874_921_777_190_9),
            (49.0 / 50.0, 0.198_997_487_421_324),
        ] {
            for passes in [16u32, 64] {
                let (x, press, stalled) = after(turn, WALL_PRICE, passes);
                assert!(
                    press > 100.0,
                    "turn {turn:?}: the wall is pressed ({press} N)"
                );
                assert_eq!(stalled, 0);
                for price in [WALL_PRICE * 4, WALL_PRICE * 16] {
                    let (other, other_press, other_stalled) = after(turn, price, passes);
                    assert_eq!(other_stalled, 0, "price {price}, {passes} passes");
                    let far = x
                        .iter()
                        .zip(&other)
                        .fold(0.0f64, |m, (a, b)| m.max((a - b).abs()));
                    let off = (other_press - press).abs() / press;
                    println!(
                        "price turn {:.3} passes {passes} at {price}: {far:.3e} m from that at {WALL_PRICE}, press {other_press} against {press} N ({off:.2e})",
                        turn.1
                    );
                    worst = (worst.0.max(far), worst.1.max(off));
                }
            }
        }
        println!("price worst: {:.3e} m, press {:.3e}", worst.0, worst.1);
        // (the wall's field is an f32's, 7.5e-9 m here)
        assert!(worst.0 <= 1.0e-8, "{:e} m between the prices", worst.0);
        assert!(
            worst.1 <= 1.0e-5,
            "the press differs by {:e} of it",
            worst.1
        );
    }
}

#[cfg(test)]
mod wall_solve {
    //! The walls' pushes on a row of links against all the ways of choosing which links are
    //! on their walls, each solved by elimination in f64: the one choice with no pull and no
    //! link left short.
    #![allow(
        clippy::float_arithmetic,
        clippy::cast_precision_loss,
        clippy::needless_range_loop,
        reason = "the reference solve is f64 over a few rows"
    )]
    use super::{settle_walls, Fix128};

    fn fx(v: f64) -> Fix128 {
        Fix128::from_f64(v)
    }

    /// every subset of links on their walls, the pushes of each by elimination; the subset
    /// whose pushes do not pull and leave no other link short
    fn by_trying_all(diag: &[f64], next: &[f64], lack: &[f64]) -> (Vec<f64>, Vec<bool>) {
        let n = diag.len();
        let entry = |i: usize, j: usize| {
            if i == j {
                diag[i]
            } else if i + 1 == j {
                next[i]
            } else if j + 1 == i {
                next[j]
            } else {
                0.0
            }
        };
        let mut found = Vec::new();
        for set in 0u32..(1 << n) {
            let rows: Vec<usize> = (0..n).filter(|k| set >> k & 1 == 1).collect();
            let m = rows.len();
            let mut a = vec![vec![0.0f64; m + 1]; m];
            for (r, &i) in rows.iter().enumerate() {
                for (c, &j) in rows.iter().enumerate() {
                    a[r][c] = entry(i, j);
                }
                a[r][m] = lack[i];
            }
            for c in 0..m {
                let pivot = (c..m)
                    .max_by(|x, y| a[*x][c].abs().total_cmp(&a[*y][c].abs()))
                    .expect("a row");
                a.swap(c, pivot);
                for r in 0..m {
                    if r != c {
                        let by = a[r][c] / a[c][c];
                        for q in c..=m {
                            a[r][q] -= by * a[c][q];
                        }
                    }
                }
            }
            let mut p = vec![0.0f64; n];
            for (r, &i) in rows.iter().enumerate() {
                p[i] = a[r][m] / a[r][r];
            }
            let fits = (0..n).all(|i| {
                let after: f64 = (0..n).map(|j| entry(i, j) * p[j]).sum::<f64>() - lack[i];
                if set >> i & 1 == 1 {
                    p[i] >= 0.0
                } else {
                    after >= 0.0
                }
            });
            if fits {
                found.push((p, (0..n).map(|k| set >> k & 1 == 1).collect()));
            }
        }
        assert_eq!(found.len(), 1, "one choice fits");
        found.remove(0)
    }

    fn check(diag: &[f64], next: &[f64], lack: &[f64], rounds_needed: usize) {
        let (want, want_on) = by_trying_all(diag, next, lack);
        let to = |v: &[f64]| v.iter().map(|x| fx(*x)).collect::<Vec<_>>();
        let able = vec![true; diag.len()];
        let (push, on, settled) = settle_walls(&to(diag), &to(next), &to(lack), &able, 8);
        assert!(settled, "not settled in 8 rounds");
        assert_eq!(on, want_on);
        for k in 0..diag.len() {
            let got = if on[k] { push[k].to_f64() } else { 0.0 };
            assert!(
                (got - want[k]).abs() <= 1.0e-12,
                "link {k}: push {got}, expected {}",
                want[k]
            );
        }
        // one round fewer than the choice takes is reported, not passed off as settled
        if rounds_needed > 1 {
            let (_, _, early) =
                settle_walls(&to(diag), &to(next), &to(lack), &able, rounds_needed - 1);
            assert!(!early, "settled in fewer rounds than the choice takes");
        }
    }

    #[test]
    fn short_links_side_by_side_are_pushed_together() {
        // a push on a link shortens its neighbours: every short link gets a push, each more
        // than it would alone (alone: 0.5 each)
        check(&[2.0, 2.0, 2.0], &[-1.0, -1.0, 0.0], &[1.0, 1.0, 1.0], 1);
    }

    #[test]
    fn a_link_its_neighbours_would_leave_short_comes_onto_its_wall() {
        // the second link is longer than its walls ask by 0.2; the first's push (0.5 alone)
        // would shorten it by 0.5: it comes on, and the two are solved together (0.6, 0.2)
        check(&[2.0, 2.0], &[-1.0, 0.0], &[1.0, -0.2], 2);
    }

    #[test]
    fn a_short_link_held_up_by_its_neighbour_is_taken_off_its_wall() {
        // where a neighbour's push lengthens a link (a positive coupling), the three solved
        // together give the middle one a pull (−0.4): it is taken off, the outer two are
        // solved alone (0.5 each) and leave it 0.3 longer than its walls ask
        check(&[2.0, 2.0, 2.0], &[1.5, -0.5, 0.0], &[1.0, 0.2, 1.0], 2);
    }

    #[test]
    fn a_link_with_no_condition_of_its_own_stays_off() {
        let to = |v: &[f64]| v.iter().map(|x| fx(*x)).collect::<Vec<_>>();
        let (push, on, settled) = settle_walls(
            &to(&[2.0, 0.0, 2.0]),
            &to(&[0.0, 0.0, 0.0]),
            &to(&[1.0, 1.0, 1.0]),
            &[true, false, true],
            8,
        );
        assert!(settled);
        assert_eq!(on, [true, false, true]);
        assert_eq!(push[1], Fix128::ZERO);
        assert!((push[0].to_f64() - 0.5).abs() <= 1.0e-12);
    }
}

#[cfg(test)]
#[path = "thick_chain_killing_tests.rs"]
mod killing_tests;
