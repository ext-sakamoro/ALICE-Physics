//! Hands on a world's bodies: a blow that spreads from a point, and holding a body at a place while everything else
//! keeps its weight.
//!
//! A hold is a critically damped spring to a place, in the world's own joints, so it is solved inside the substeps,
//! is in `snapshot_world` and `state_digest`, and is undone by removing it. A body held to `x_t` moves as
//! `x(t) = x_t + (x0 + (v0 + ω x0) t) e^(−ωt)` with `x0` measured from `x_t`, whatever its mass, and comes to rest at
//! the place under gravity: the spring's other end is lifted by the sag `m g / k`. With the world's sleeping on (the
//! default) that holds only until the island sleeps: see the known defect under **Range**.
//!
//! # MODEL — a blow from a point, and holds by critically damped springs
//!
//! **Equations.** A blow: each dynamic body at distance `d` from `center`, `0 < d < R`, gets the impulse
//! `J = s (1 − d/R) (x − c)/d` ([`PhysicsWorld::apply_radial_impulse`](crate::solver::PhysicsWorld::apply_radial_impulse)), so `Δv = J / m`. A hold: a spring joint
//! (`rest_length` 0) between the body and a static anchor at the place, `k = m ω²`, `c = 2 m ω` (critical damping,
//! `ζ = 1`) ([`Holds::hold`](crate::holds::Holds::hold), [`Holds::form`](crate::holds::Holds::form); [`Holds::form_matched`](crate::holds::Holds::form_matched) first pairs the
//! bodies with the places at the least sum of squared distances, [`crate::assign`]); the anchor is lifted by the sag `g / ω²` so the body rests at the place
//! under gravity (`Holds::lifted`). The world's spring solve makes each substep the backward Euler step of
//! `m x'' = −k (x − x_a) − c x'`, so a held body follows `x(t) = x_t + (x0 + (v0 + ω x0) t) e^(−ωt)` within the
//! scheme's first-order error in `h` ([`Holds::move_to`](crate::holds::Holds::move_to) moves the place, keeping `k`).
//!
//! **Units.** SI: positions m, `R` m, `s` N·s, `ω` rad/s, `k` N/m, `c` N·s/m, `m` kg, `g` m/s². Every quantity is
//! `Fix128` (Q64.64), so a run replays bit for bit.
//!
//! **Conservation.** A blow adds momentum `Σ J` (zero for bodies placed symmetrically about the centre) and kinetic
//! energy; nothing else changes. A hold is an external force: the held body's momentum and energy are not conserved
//! while held, and the damper takes energy out at the rate `c |v|²` (critical: no overshoot of the place). Let go, the
//! body keeps its velocity (nothing is added or taken at release).
//!
//! **Range.** Any time step: the backward Euler spring is unconditionally stable and free of overshoot for `ζ ≥ 1`
//! (`solve_spring_joint`). A radius not above zero reaches nothing (returns 0); a body at the centre has no direction
//! and is left alone; static and kinematic bodies are refused (`HoldError::NotDynamic`), as are `ω ≤ 0`
//! (`HoldError::BadOmega`), an unknown body, a second hold on a held body, and a `form` with any such body (refused
//! whole, nothing changes). Values must keep `m ω²` inside `Fix128`; beyond that the arithmetic wraps (not detected).
//! Known defect `physics-hold-sleep-creep`: with the world's sleeping on (the default) the island can go to sleep
//! before the spring is at rest, and the sleeping body still creeps from the place, by over a millimetre between 3 s
//! and 20 s; with sleeping off it stays within the scheme's bound (`held_for_long_with_sleep_off_it_stays_at_its_place`,
//! the ignored `held_for_long_with_sleep_on_it_stays_at_its_place` tracks the defect).
//!
//! **Approximations.** The blow is instantaneous (no duration, no shape: it acts at the centre of mass, so it gives no
//! spin) and falls off linearly with distance; the hold acts at the centre of mass (no torque) and ignores what the
//! place is (no contact with the hand); the trajectory is the scheme's, first order in `h` against the continuous
//! closed form.
//!
//! **Validation.** `tests/analytic_holds.rs::a_blow_gives_each_body_the_impulse_it_states::a_blow_goes_along_the_way_from_the_centre_in_any_direction::a_negative_blow_pulls_in_and_equal_bodies_either_side_cancel::a_blow_leaves_what_cannot_move_and_what_has_no_way_alone::a_hold_follows_the_closed_form_at_any_mass::a_hold_follows_the_closed_form_at_more_substeps_and_closer::under_gravity_it_comes_to_the_place_not_below_it::a_hold_does_not_overshoot::let_go_it_keeps_its_velocity_and_falls_as_free_fall::what_cannot_be_held_is_refused_and_nothing_changes::a_hold_is_in_the_digest_and_survives_a_snapshot_bit_for_bit::form_matched_holds_each_body_at_its_least_sum_place_and_refuses_whole`
//!
//! **Tiers.** L0 only.

use crate::assign::{assign_min_sq, AssignError};
use crate::filter::CollisionFilter;
use crate::joint::{Joint, SpringJoint};
use crate::math::{Fix128, Vec3Fix};
use crate::solver::{BodyType, PhysicsWorld, RigidBody};
#[cfg(not(feature = "std"))]
use alloc::vec::Vec;

/// Why a hold was refused
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HoldError {
    /// There is no such body
    NoBody(usize),
    /// A static or kinematic body cannot be pulled by a spring
    NotDynamic(usize),
    /// The body is not held
    NotHeld(usize),
    /// `omega` is not greater than zero
    BadOmega,
    /// The body is already held
    AlreadyHeld(usize),
}

/// Why [`Holds::form_matched`] was refused
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MatchError {
    /// A body cannot be held (as [`Holds::form`] refuses it)
    Hold(HoldError),
    /// The bodies cannot be paired with the places ([`crate::assign::assign_min_sq`])
    Assign(AssignError),
}

impl PhysicsWorld {
    /// A blow from `center`: each dynamic body within `radius` gets the impulse `strength (1 − d/radius)` along the
    /// way from the centre to it, a negative strength pulling it in. A body at the very centre has no such way and
    /// is left alone. Bodies it reaches are woken. Returns how many it reached; none for a radius that is not
    /// positive.
    pub fn apply_radial_impulse(
        &mut self,
        center: Vec3Fix,
        radius: Fix128,
        strength: Fix128,
    ) -> usize {
        if radius <= Fix128::ZERO {
            return 0;
        }
        let mut reached = 0;
        for i in 0..self.bodies.len() {
            if self.bodies[i].body_type != BodyType::Dynamic {
                continue;
            }
            let way = self.bodies[i].position - center;
            let d = way.length();
            if d >= radius || d <= Fix128::ZERO {
                continue;
            }
            let along = strength * (Fix128::ONE - d / radius) / d;
            self.bodies[i].apply_impulse(way * along);
            self.wake_body(i);
            reached += 1;
        }
        reached
    }
}

/// The hands on one world. They keep only the index of a static body the springs start from, so after
/// `restore_world` the same value goes on working, and everything else about a hold is in the world.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Holds {
    anchor: usize,
}

impl Holds {
    /// New hands: adds one static body at the origin that collides with nothing
    #[must_use]
    pub fn new(world: &mut PhysicsWorld) -> Self {
        let anchor = world.add_body(RigidBody::new_static(Vec3Fix::ZERO));
        world.set_body_filter(anchor, CollisionFilter::NONE);
        Self { anchor }
    }

    /// The joint that holds `body`, if any
    fn joint_of(&self, world: &PhysicsWorld, body: usize) -> Option<usize> {
        world.joints.iter().position(
            |j| matches!(j, Joint::Spring(s) if s.body_a == self.anchor && s.body_b == body),
        )
    }

    fn holdable(&self, world: &PhysicsWorld, body: usize) -> Result<(), HoldError> {
        let b = world.bodies.get(body).ok_or(HoldError::NoBody(body))?;
        if b.body_type != BodyType::Dynamic || body == self.anchor {
            return Err(HoldError::NotDynamic(body));
        }
        if self.joint_of(world, body).is_some() {
            return Err(HoldError::AlreadyHeld(body));
        }
        Ok(())
    }

    /// Where the spring has to start for `body` to rest at `target` under its weight, `sag_per_omega2` being the
    /// inverse of ω²: the body hangs below the spring's end by `g / ω²`
    fn lifted(
        world: &PhysicsWorld,
        body: usize,
        target: Vec3Fix,
        inverse_omega2: Fix128,
    ) -> Vec3Fix {
        let g = world.config.gravity * world.bodies[body].gravity_scale;
        target - g * inverse_omega2
    }

    /// Hold `body` at `target`, reaching it at the rate `omega` (radians per second)
    pub fn hold(
        &self,
        world: &mut PhysicsWorld,
        body: usize,
        target: Vec3Fix,
        omega: Fix128,
    ) -> Result<(), HoldError> {
        self.holdable(world, body)?;
        if omega <= Fix128::ZERO {
            return Err(HoldError::BadOmega);
        }
        self.add_hold(world, body, target, omega);
        Ok(())
    }

    fn add_hold(&self, world: &mut PhysicsWorld, body: usize, target: Vec3Fix, omega: Fix128) {
        let mass = Fix128::ONE / world.bodies[body].inv_mass;
        let start = Self::lifted(world, body, target, Fix128::ONE / (omega * omega));
        world.add_joint(Joint::Spring(SpringJoint::new(
            self.anchor,
            body,
            start,
            Vec3Fix::ZERO,
            Fix128::ZERO,
            mass * omega * omega,
            Fix128::from_int(2) * mass * omega,
        )));
        world.wake_body(body);
    }

    /// Move the place a held body is going to
    pub fn move_to(
        &self,
        world: &mut PhysicsWorld,
        body: usize,
        target: Vec3Fix,
    ) -> Result<(), HoldError> {
        let idx = self.joint_of(world, body).ok_or(HoldError::NotHeld(body))?;
        let mass = Fix128::ONE / world.bodies[body].inv_mass;
        let stiffness = match &world.joints[idx] {
            Joint::Spring(s) => s.stiffness,
            _ => return Err(HoldError::NotHeld(body)),
        };
        let start = Self::lifted(world, body, target, mass / stiffness);
        if let Joint::Spring(s) = &mut world.joints[idx] {
            s.local_anchor_a = start;
        }
        world.wake_body(body);
        Ok(())
    }

    /// Let go: the body keeps its velocity and its weight
    pub fn release(&self, world: &mut PhysicsWorld, body: usize) -> Result<(), HoldError> {
        let idx = self.joint_of(world, body).ok_or(HoldError::NotHeld(body))?;
        world.remove_joint(idx);
        world.wake_body(body);
        Ok(())
    }

    /// Hold each of `bodies` at the place at the same position in `targets`: all, or on an error none. The pieces of
    /// something that forms
    pub fn form(
        &self,
        world: &mut PhysicsWorld,
        bodies: &[usize],
        targets: &[Vec3Fix],
        omega: Fix128,
    ) -> Result<(), HoldError> {
        if omega <= Fix128::ZERO {
            return Err(HoldError::BadOmega);
        }
        for (k, &body) in bodies.iter().enumerate() {
            self.holdable(world, body)?;
            if targets.get(k).is_none() {
                return Err(HoldError::NoBody(body));
            }
            if bodies[..k].contains(&body) {
                return Err(HoldError::AlreadyHeld(body));
            }
        }
        for (&body, &target) in bodies.iter().zip(targets) {
            self.add_hold(world, body, target, omega);
        }
        Ok(())
    }

    /// Hold `bodies` at `targets`, each body at the place [`crate::assign::assign_min_sq`] pairs it with: the pairing
    /// with the least sum of squared distances from where the bodies are now, ties to the lexicographically smallest.
    /// Returns the pairing (`bodies[k]` goes to `targets[π(k)]`). All, or on an error none, as [`Self::form`]
    ///
    /// # Errors
    /// [`MatchError::Hold`] for a body [`Self::form`] refuses (checked before the pairing) or `ω ≤ 0`,
    /// [`MatchError::Assign`] when the counts differ or a distance leaves the `Fix128` range.
    pub fn form_matched(
        &self,
        world: &mut PhysicsWorld,
        bodies: &[usize],
        targets: &[Vec3Fix],
        omega: Fix128,
    ) -> Result<Vec<usize>, MatchError> {
        if omega <= Fix128::ZERO {
            return Err(MatchError::Hold(HoldError::BadOmega));
        }
        for (k, &body) in bodies.iter().enumerate() {
            self.holdable(world, body).map_err(MatchError::Hold)?;
            if bodies[..k].contains(&body) {
                return Err(MatchError::Hold(HoldError::AlreadyHeld(body)));
            }
        }
        let from: Vec<Vec3Fix> = bodies.iter().map(|&b| world.bodies[b].position).collect();
        let pairing = assign_min_sq(&from, targets).map_err(MatchError::Assign)?;
        let places: Vec<Vec3Fix> = pairing.iter().map(|&j| targets[j]).collect();
        self.form(world, bodies, &places, omega)
            .map_err(MatchError::Hold)?;
        Ok(pairing)
    }

    /// Let go of everything these hands hold. Returns how many
    pub fn release_all(&self, world: &mut PhysicsWorld) -> usize {
        let mut count = 0;
        // from the end, which keeps the order of what stays: it is part of the state
        for idx in (0..world.joints.len()).rev() {
            if let Joint::Spring(s) = &world.joints[idx] {
                if s.body_a == self.anchor {
                    let body = s.body_b;
                    world.remove_joint(idx);
                    world.wake_body(body);
                    count += 1;
                }
            }
        }
        count
    }

    /// Whether `body` is held
    #[must_use]
    pub fn holds(&self, world: &PhysicsWorld, body: usize) -> bool {
        self.joint_of(world, body).is_some()
    }
}

// The oracle (the blow from a point, the critically damped holds, `form` and `form_matched`
// against the least-sum pairing) also runs as part of the lib tests, so the coverage the lib
// tests measure includes this module.
#[cfg(test)]
// `form_matched`: form_matched_holds_each_body_at_its_least_sum_place_and_refuses_whole
#[path = "../tests/analytic_holds.rs"]
mod analytic_holds_oracle;
