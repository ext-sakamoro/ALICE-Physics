//! Drops that hang under an edge: [`ParticleSystem::step_with_held_drops`].
//!
//! # MODEL — where a parcel hangs, what joins it, and a target that moves
//!
//! **Equations.** `ĝ` is the direction of gravity, `l` the foot radius and the limit those of
//! [`crate::hanging_drop`], `s` the held slope, `τ` the landing tolerance (`max_travel / 2^24` + 8 f32 ulps).
//! - **One normal decides.** From the point `l` below a parcel the nearest surface point and its normal `n_b` are read.
//!   They count when that point is more than `τ` outside, and when the parcel's own normal does not point up by more
//!   than `s` or the surface point is the parcel's own place. Otherwise the parcel's own normal counts.
//! - **Held** where `n_b · ĝ > 0` and `|ĝ − n_b (ĝ · n_b)| < s`, at that surface point. Else it runs with the part of
//!   gravity across `n_b`, or across its own normal when that part points into the solid, and the drag of the run-off
//!   step: `v ← (v_t + g_t dt) / (1 + c dt)`, on a slanting edge `|g| sin α / c` in the end.
//! - **Over an edge** the straight move ends outside. The normal is read there, the velocity loses its part along it,
//!   and the overshoot goes on in the new direction.
//! - **Joining.** Arrivals of one step, sorted by target, place, mass and the rest of their bits, join the nearest held
//!   drop of their target that is closer than the rule's reach and connected: its height differs by at most `s` times
//!   the distance, and along the straight line between the two the field stays within `l / 4` of 0, read every `l / 2`.
//! - **Falling.** A mass above the limit lets go what [`crate::hanging_drop`] says; the parcel that took it above
//!   holds the rest. With no parcel joined in that step the whole drop falls. One fall per drop and step.
//! - **A target that moves** says where each surface point goes. Its parcels go along, with a velocity relative to the
//!   surface, turned with it. Up to the parcel's own radius `(3 m / (4 π ρ))^(1/3)` off the surface they are put back
//!   on it; farther outside they are free, deeper inside they are enclosed and taken out. What leaves takes the
//!   velocity of its place along, what lands loses it (read one step back along the motion).
//!
//! **Units.** SI; a particle's `mass` is the liquid's (kg).
//!
//! **Conservation.** Masses are only added and subtracted, exact on the raw bits: after every step what arrived is what
//! lives plus what the step reports as expired or enclosed. Energy and momentum are not conserved, as in the run-off.
//!
//! **Valid range.** That of the run-off step, `l ≤ max_travel`, and a motion right within the parcel's radius.
//!
//! **Approximations.**
//! - A held target keeps all its liquid however fast it runs; nothing is shaken off by a jerk; drops hang where they
//!   began, with no wavelength of their own.
//! - Landing tests the drop's path against the target after its motion. A target thinner than its way in one step can
//!   pass over a free drop, and a landing place can be off by that way.
//! - Where both a sharp edge and the shape's own reading decide the limit, see [`crate::hanging_drop`].
//!
//! **Validation.** `tests/analytic_particle_held_drops.rs`: `water_runs_round_the_edges_to_the_lowest_place`,
//! `low_corners_of_every_angle_hold`, `along_a_slanting_edge_it_runs_at_the_speed_of_the_slope`,
//! `the_bits_of_each_drop_name_its_parcels`, `drops_fall_as_often_as_the_inflow_says`,
//! `drops_join_only_along_the_solid`, `a_full_line_is_spaced_as_renyi_says`, `no_step_loses_mass`,
//! `without_holding_it_is_the_run_off_step`, `held_rain_digest_is_pinned`. `tests/analytic_particle_held_moving.rs`:
//! `on_an_evenly_moving_box_everything_happens_as_at_rest`, `a_carried_and_turned_box_keeps_its_drops`,
//! `after_a_turn_the_drop_hangs_at_the_new_low_side`, `a_wrong_motion_is_mended_up_to_the_drops_radius`,
//! `a_torn_bar_keeps_both_sides_and_frees_the_middle`, `setting_back_a_stored_copy_repeats_every_step`.
//!
//! **Tiers.** L0 only.

use super::{
    first_landing, refuse_walled_targets, run_down, settle, slide, Checked, Hold, LandingEvent,
    LandingRefusal, LandingTarget, Particle, ParticleSystem, RunOff, SurfaceRecord,
    LANDING_BISECTIONS, MAX_LANDING_SAMPLES,
};
use crate::hanging_drop::{
    read_underside, Carried, HoldRefusal, HoldRule, Holding, LimitBasis, Scale,
};
use crate::math::{Fix128, Vec3Fix};
use crate::rng::DeterministicRng;
use core::cell::Cell;
use core::cmp::Ordering;

#[cfg(not(feature = "std"))]
use alloc::vec::Vec;

/// What a target does with the parcels on it, and how it moves in this step.
#[derive(Clone, Copy, Default)]
pub struct HeldTarget<'a> {
    /// How it holds them.
    pub holding: Holding,
    /// Where the surface point that was here before the step lies after it; `None` for a target that does not move.
    /// It is the displacement of the whole step, and the field given to the step is the one after it. It has to be
    /// right within the radius of the smallest parcel that matters: a parcel it takes farther into the solid is taken
    /// out and reported in [`HeldEvents::enclosed`].
    pub motion: Option<&'a dyn Fn(Vec3Fix) -> Carried>,
}

impl core::fmt::Debug for HeldTarget<'_> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("HeldTarget")
            .field("holding", &self.holding)
            .field("moves", &self.motion.is_some())
            .finish()
    }
}

/// A drop that hangs.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HeldDrop {
    /// Index of its particle.
    pub particle: usize,
    /// Index of its target.
    pub target: usize,
    /// Where it hangs.
    pub place: Vec3Fix,
    /// The outward normal there.
    pub normal: Vec3Fix,
    /// Its mass (kg).
    pub mass: Fix128,
    /// The largest mass that hangs there (kg).
    pub limit: Fix128,
    /// Where the limit comes from.
    pub limit_basis: LimitBasis,
}

/// A parcel that joined a held drop.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HeldJoin {
    /// The particle that joined.
    pub from: usize,
    /// The particle of the held drop.
    pub into: usize,
    /// The mass it gave.
    pub mass: Fix128,
}

/// A drop that fell.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HeldFall {
    /// The particle that hung and now falls.
    pub particle: usize,
    /// The mass that falls.
    pub mass: Fix128,
    /// The particle that holds the rest, `None` when the whole drop fell.
    pub rest: Option<usize>,
}

/// A particle that left the system, with its mass.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HeldLoss {
    /// Index of its slot.
    pub particle: usize,
    /// Its mass.
    pub mass: Fix128,
}

/// What happened in one [`ParticleSystem::step_with_held_drops`].
#[non_exhaustive]
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct HeldEvents {
    /// Particles that landed.
    pub landed: Vec<LandingEvent>,
    /// Particles that left a surface as free particles, not by a fall.
    pub dripped: Vec<usize>,
    /// Particles that hang since this step.
    pub held: Vec<usize>,
    /// Parcels that joined a drop.
    pub joined: Vec<HeldJoin>,
    /// Drops that fell.
    pub fallen: Vec<HeldFall>,
    /// Drops that run again.
    pub running: Vec<usize>,
    /// Particles whose surface is gone or too far: free from where they were.
    pub set_free: Vec<usize>,
    /// Particles a solid closed over: taken out.
    pub enclosed: Vec<HeldLoss>,
    /// Particles that died of age.
    pub expired: Vec<HeldLoss>,
}

/// What a hanging drop keeps from step to step beside its particle and its place
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct HeldState {
    pub(super) normal: Vec3Fix,
    pub(super) limit: Fix128,
    pub(super) basis: LimitBasis,
}

/// The constants of one step
struct Step<'s> {
    dt: Fix128,
    gravity: Vec3Fix,
    down: Vec3Fix,
    slowing: Fix128,
    max_travel: Fix128,
    run_off: RunOff,
    rule: &'s HoldRule,
    /// `None` when no target holds
    scale: Option<Scale>,
}

/// What a parcel on a holding target does next
enum Decision {
    /// It hangs at this place with this normal
    Hang(Vec3Fix, Vec3Fix),
    /// It runs across this normal
    Run(Vec3Fix),
}

/// How a parcel's run over a holding target ended
enum Ran {
    /// Still running
    On,
    /// It hangs at this place with this normal
    Hang(Vec3Fix, Vec3Fix),
    /// No surface within reach
    Off,
}

/// A drop that hangs, while the step is worked out
struct Drop {
    target: usize,
    particle: usize,
    place: Vec3Fix,
    carried: Vec3Fix,
    state: HeldState,
    /// its limit was read in this step
    read: bool,
    /// a parcel joined it in this step
    joined: bool,
    /// it fell in this step
    fell: bool,
    /// it hangs since this step
    new: bool,
}

/// A parcel that reached a place to hang in this step
struct Arrival {
    target: usize,
    particle: usize,
    place: Vec3Fix,
    normal: Vec3Fix,
    carried: Vec3Fix,
}

fn by_place(a: Vec3Fix, b: Vec3Fix) -> Ordering {
    (a.x, a.y, a.z).cmp(&(b.x, b.y, b.z))
}

impl Step<'_> {
    /// The distance within which a point counts as on the surface
    fn tolerance(&self, target: &Checked<'_, '_>, point: Vec3Fix) -> Fix128 {
        self.max_travel / Fix128::from_int(1_i64 << LANDING_BISECTIONS) + target.read_floor(point)
    }

    fn pull(&self, n: Vec3Fix) -> Vec3Fix {
        self.gravity - n * self.gravity.dot(n)
    }

    /// The velocity after a step's pull and drag across the normal `n`
    fn driven(&self, v: Vec3Fix, n: Vec3Fix) -> Vec3Fix {
        (v - n * v.dot(n) + self.pull(n) * self.dt) * self.slowing
    }

    /// Whether an underside of this normal is level enough to hang under
    fn holds(&self, n: Vec3Fix) -> bool {
        let c = n.dot(self.down);
        c > Fix128::ZERO && (self.down - n * c).length() < self.rule.held_slope()
    }

    /// Hang or run, for a parcel at `at` on the surface with the normal `own`; `l` is the drop's foot radius
    fn decide(&self, target: &Checked<'_, '_>, at: Vec3Fix, own: Vec3Fix, l: Fix128) -> Decision {
        let below = at + self.down * l;
        if let Some((c, n)) = target.surface(below, self.max_travel) {
            let tolerance = self.tolerance(target, below);
            let outside = (below - c).dot(n) > tolerance;
            let own_place = || (c - at).length() <= tolerance;
            if outside && (own.dot(self.down) >= -self.rule.held_slope() || own_place()) {
                if self.holds(n) {
                    let (place, _) = settle(target, c, self.max_travel).unwrap_or((c, n));
                    return Decision::Hang(place, n);
                }
                // a pull into the solid would press the parcel against its own wall
                let least = -self.gravity.length().shr_bits(20);
                if self.pull(n).dot(own) >= least {
                    return Decision::Run(n);
                }
            }
        }
        if self.holds(own) {
            Decision::Hang(at, own)
        } else {
            Decision::Run(own)
        }
    }

    /// One step of a parcel over a holding target
    fn run(&self, target: &Checked<'_, '_>, particle: &mut Particle, l: Fix128) -> Ran {
        let Some((mut at, mut own)) = settle(target, particle.position, self.max_travel) else {
            return Ran::Off;
        };
        // the velocity without this step's pull; it loses a part at every edge
        let mut base = particle.velocity;
        let mut left = self.dt;
        let mut line: Option<Vec3Fix> = None;
        for _ in 0..MAX_LANDING_SAMPLES {
            let across = match self.decide(target, at, own, l) {
                Decision::Hang(place, normal) => {
                    particle.position = place;
                    particle.velocity = Vec3Fix::ZERO;
                    return Ran::Hang(place, normal);
                }
                Decision::Run(n) => n,
            };
            let v = match line {
                Some(l) => l * ((base.dot(l) + self.gravity.dot(l) * self.dt) * self.slowing),
                None => self.driven(base, across),
            };
            particle.velocity = v;
            let speed = v.length();
            if left <= Fix128::ZERO || speed.is_zero() {
                break;
            }
            let time = left.min(self.max_travel.half() / speed);
            let end = at + v * time;
            let Some(d) = target.distance(end, self.max_travel) else {
                return Ran::Off;
            };
            let tolerance = self.tolerance(target, end);
            let next = if d > tolerance {
                // over an edge or along a convex curve
                let Some((c, n)) = target.surface(end, self.max_travel) else {
                    return Ran::Off;
                };
                if let Some(l) = line.take() {
                    base = l * base.dot(l);
                }
                base = base - n * base.dot(n);
                let v = self.driven(base, n);
                particle.velocity = v;
                // the overshoot, and enough of it that the parcel does not stop on the edge itself
                let over = (d + tolerance * Fix128::from_int(8)) / (speed * time);
                settle(
                    target,
                    c + v * (time * over.min(Fix128::ONE)),
                    self.max_travel,
                )
            } else {
                let hold = Hold {
                    velocity: v,
                    gravity: self.gravity,
                    dt: self.dt,
                };
                slide(target, at, v * time, self.max_travel, hold).map(|(p, n, l)| {
                    if let Some(l) = l {
                        base = l * base.dot(l);
                        line = Some(l);
                        particle.velocity = l * v.dot(l);
                    }
                    (p, n)
                })
            };
            let Some(next) = next else {
                return Ran::Off;
            };
            (at, own) = next;
            left = left - time;
            if left <= Fix128::ZERO {
                break;
            }
        }
        particle.position = at;
        Ran::On
    }

    /// The limit at `place` and where it comes from; `None` when the field refused a read
    fn limit(
        &self,
        target: &Checked<'_, '_>,
        holding: Holding,
        scale: Scale,
        place: Vec3Fix,
    ) -> Option<(Fix128, LimitBasis)> {
        if let Holding::Tip(r) = holding {
            return HoldRule::tip_limit(scale, r).map(|m| (m, LimitBasis::Tip));
        }
        let (r, basis) = read_underside(
            |off| target.distance(place + off, self.max_travel),
            self.down,
            scale.foot,
            target.read_floor(place),
        )?;
        Some((self.rule.round_limit(scale, r), basis))
    }

    /// Whether the solid goes on between two places of one height
    fn connected(&self, target: &Checked<'_, '_>, a: Vec3Fix, b: Vec3Fix, l: Fix128) -> bool {
        let way = b - a;
        let length = way.length();
        let tolerance = self.tolerance(target, a);
        if way.dot(self.down).abs() > self.rule.held_slope() * length + tolerance {
            return false;
        }
        let pieces = (length / l.half()).ceil().hi.max(1);
        (1..pieces).all(|k| {
            target
                .distance(a + way * Fix128::from_ratio(k, pieces), self.max_travel)
                .is_some_and(|d| d.abs() <= l.half().half())
        })
    }

    /// A parcel that lets go: free, its own radius below its place, with the velocity of that place
    fn let_go(&self, particle: &mut Particle, carried: Vec3Fix) {
        particle.position = particle.position + self.down * self.rule.radius(particle.mass);
        particle.velocity = carried;
    }

    /// Carry a parcel along with its target ([`HeldTarget::motion`]): the velocity of its place, `None` when it was set
    /// free or taken out and does not move any more in this step
    fn carry(
        &self,
        target: &Checked<'_, '_>,
        motion: Option<&dyn Fn(Vec3Fix) -> Carried>,
        record: SurfaceRecord,
        particle: &mut Particle,
        index: usize,
        events: &mut HeldEvents,
    ) -> Option<Vec3Fix> {
        let Some(motion) = motion else {
            return Some(Vec3Fix::ZERO);
        };
        let before = particle.position;
        let Carried::To(after) = motion(before) else {
            particle.velocity = particle.velocity + record.carried;
            events.set_free.push(index);
            return None;
        };
        let carried = (after - before) / self.dt;
        let speed = particle.velocity.length();
        let way = speed * self.dt;
        if !way.is_zero() {
            // the direction turns with the surface; a point beyond a tear says nothing about it
            if let Carried::To(ahead) = motion(before + particle.velocity * self.dt) {
                let turned = ahead - after;
                let length = turned.length();
                if length > way.half() && length < way.double() {
                    particle.velocity = turned * (speed / length);
                }
            }
        }
        particle.position = after;
        if !matches!(target.target, LandingTarget::Query(_)) {
            let bound = self
                .rule
                .radius(particle.mass)
                .max(self.tolerance(target, after));
            // a refused read is kept in the target and ends the step
            let d = target
                .distance(after, self.max_travel)
                .unwrap_or(Fix128::ZERO);
            if d > bound {
                particle.velocity = particle.velocity + carried;
                events.set_free.push(index);
                return None;
            }
            if d < -bound {
                enclose(particle, index, events);
                return None;
            }
        }
        Some(carried)
    }
}

/// A parcel a solid closed over: out of the system, with its mass in the report
fn enclose(particle: &mut Particle, index: usize, events: &mut HeldEvents) {
    particle.alive = false;
    events.enclosed.push(HeldLoss {
        particle: index,
        mass: particle.mass,
    });
}

/// The velocity of the surface at `at`, a place on it after `motion`: from one step back along it
fn velocity_at(motion: &dyn Fn(Vec3Fix) -> Carried, at: Vec3Fix, dt: Fix128) -> Vec3Fix {
    let Carried::To(next) = motion(at) else {
        return Vec3Fix::ZERO;
    };
    let before = at + at - next;
    match motion(before) {
        Carried::To(now) => (now - before) / dt,
        Carried::Gone => Vec3Fix::ZERO,
    }
}

impl ParticleSystem {
    /// Step like [`Self::step_with_run_off`], with drops that hang: on a target whose [`HeldTarget::holding`] is not
    /// [`Holding::Drips`] a parcel runs round every edge to the underside, hangs where that is level, takes in what
    /// arrives within the rule's reach, and falls in part once it is heavier than `rule` lets hang there.
    ///
    /// `held` has one entry per target. With every one the default the step is [`Self::step_with_run_off`] bit for bit,
    /// except that it also reports the particles that died of age. On a holding target `run_off.drip_cos` is not used.
    ///
    /// Without a motion the limit of a drop is read when it begins to hang and when a parcel joins it: a shape that
    /// changes needs [`HeldTarget::motion`], which has it read in every step.
    ///
    /// A target that moves farther than `max_travel` in one step can run over a free drop; the drop is then reported in
    /// [`HeldEvents::enclosed`]. With `max_travel` at least the target's speed times `dt`, as far as its field reaches
    /// that deep, it lands instead. On a target that moves, [`Particle::velocity`] of what is on it is relative to the
    /// surface; [`Self::room_velocity`] gives it in the room. A caller that goes on with another step of this system
    /// has to write that velocity first: the held state and the velocity of the place end with it.
    ///
    /// # Errors
    ///
    /// [`HoldRefusal`]; nothing was moved.
    ///
    /// # Panics
    ///
    /// As [`Self::step_with_run_off`].
    #[allow(
        clippy::too_many_arguments,
        reason = "the run-off step's own five and the two of the holding"
    )]
    pub fn step_with_held_drops(
        &mut self,
        dt: Fix128,
        rng: &mut DeterministicRng,
        targets: &[LandingTarget<'_>],
        held: &[HeldTarget<'_>],
        max_travel: Fix128,
        run_off: RunOff,
        rule: &HoldRule,
    ) -> Result<HeldEvents, HoldRefusal> {
        assert!(
            max_travel > Fix128::ZERO,
            "step_with_held_drops: max_travel must be positive"
        );
        let scale = self.check_holding(targets, held, max_travel, rule)?;
        let step = Step {
            dt,
            gravity: self.gravity,
            down: self.gravity.normalize(),
            slowing: Fix128::ONE / (Fix128::ONE + run_off.drag * dt),
            max_travel,
            run_off,
            rule,
            scale,
        };
        let mut tokens = core::mem::take(&mut self.scratch_tokens);
        let result = refuse_walled_targets(targets, &mut tokens).and_then(|()| {
            if dt.is_zero() {
                return Ok(HeldEvents::default());
            }
            self.on_working_copy(rng, |sys, rng| {
                let refused = Cell::new(None);
                let checked: Vec<Checked<'_, '_>> = (0..targets.len())
                    .map(|i| Checked::new(targets, &tokens, i, &refused))
                    .collect();
                let landing = |start, displacement| {
                    first_landing(
                        start,
                        displacement,
                        dt,
                        targets,
                        &tokens,
                        &refused,
                        max_travel,
                    )
                };
                sys.held_pass(&step, rng, &checked, held, &landing, &refused)
            })
        });
        self.scratch_tokens = tokens;
        result.map_err(HoldRefusal::Landing)
    }

    /// The refusals by value; the scales when a target holds
    fn check_holding(
        &self,
        targets: &[LandingTarget<'_>],
        held: &[HeldTarget<'_>],
        max_travel: Fix128,
        rule: &HoldRule,
    ) -> Result<Option<Scale>, HoldRefusal> {
        if held.len() != targets.len() {
            return Err(HoldRefusal::Targets);
        }
        if held.iter().all(|h| h.holding == Holding::Drips) {
            return Ok(None);
        }
        let scale = rule.scale(self.gravity).ok_or(HoldRefusal::Gravity)?;
        for (i, (t, h)) in targets.iter().zip(held).enumerate() {
            if h.holding == Holding::Drips {
                continue;
            }
            if matches!(t, LandingTarget::Query(_)) {
                return Err(HoldRefusal::Query(i));
            }
            if let Holding::Tip(r) = h.holding {
                if HoldRule::tip_limit(scale, r).is_none() {
                    return Err(HoldRefusal::Tip(i));
                }
            }
        }
        if scale.foot > max_travel {
            return Err(HoldRefusal::Foot);
        }
        Ok(Some(scale))
    }

    /// The computation of [`Self::step_with_held_drops`] after its checks, on the working copy
    fn held_pass(
        &mut self,
        step: &Step<'_>,
        rng: &mut DeterministicRng,
        targets: &[Checked<'_, '_>],
        held: &[HeldTarget<'_>],
        landing: &dyn Fn(Vec3Fix, Vec3Fix) -> Option<(usize, Vec3Fix, Vec3Fix, Fix128)>,
        refused: &Cell<Option<LandingRefusal>>,
    ) -> Result<HeldEvents, LandingRefusal> {
        let mut events = HeldEvents::default();
        for ei in 0..self.emitters.len() {
            self.emit_particles(ei, step.dt, rng);
        }
        self.on_surface.resize(self.particles.len(), None);

        let mut drops: Vec<Drop> = Vec::new();
        let mut arrivals: Vec<Arrival> = Vec::new();
        for index in 0..self.particles.len() {
            let record = self.record(index).filter(|r| r.target < targets.len());
            self.on_surface[index] = None;
            let particle = &mut self.particles[index];
            if !particle.alive {
                continue;
            }
            let on = match record {
                Some(r) => {
                    let (t, motion) = (&targets[r.target], held[r.target].motion);
                    match step.carry(t, motion, r, particle, index, &mut events) {
                        Some(carried) => Some((r, carried)),
                        None => continue,
                    }
                }
                None => None,
            };
            // the target it is still on, and the velocity of its place
            let mut still_on = None;
            if let Some((r, carried)) = on {
                let t = r.target;
                let target = &targets[t];
                let holding = step.scale.filter(|_| held[t].holding != Holding::Drips);
                if let Some(scale) = holding {
                    if let Some(state) = r.held {
                        match settle(target, particle.position, step.max_travel) {
                            None => {
                                step.let_go(particle, carried);
                                particle.age = Fix128::ZERO;
                                events.fallen.push(HeldFall {
                                    particle: index,
                                    mass: particle.mass,
                                    rest: None,
                                });
                                continue;
                            }
                            Some((at, own)) => {
                                particle.position = at;
                                if let Decision::Hang(_, normal) =
                                    step.decide(target, at, own, scale.foot)
                                {
                                    drops.push(Drop {
                                        target: t,
                                        particle: index,
                                        place: at,
                                        carried,
                                        state: HeldState { normal, ..state },
                                        read: false,
                                        joined: false,
                                        fell: false,
                                        new: false,
                                    });
                                    continue;
                                }
                                events.running.push(index);
                            }
                        }
                    }
                    match step.run(target, particle, scale.foot) {
                        Ran::On => still_on = Some((t, carried)),
                        Ran::Hang(place, normal) => arrivals.push(Arrival {
                            target: t,
                            particle: index,
                            place,
                            normal,
                            carried,
                        }),
                        Ran::Off => {
                            particle.velocity = particle.velocity + carried;
                            events.dripped.push(index);
                        }
                    }
                } else if run_down(
                    particle,
                    target,
                    step.max_travel,
                    step.run_off,
                    step.gravity,
                    step.down,
                    step.slowing,
                    step.dt,
                ) {
                    still_on = Some((t, carried));
                } else {
                    particle.velocity = particle.velocity + carried;
                    events.dripped.push(index);
                }
            } else {
                // a target that moved can lie over a free drop deeper than a landing can put it out
                let covered = targets.iter().zip(held).any(|(t, h)| {
                    h.motion.is_some()
                        && t.distance(particle.position, step.max_travel)
                            .is_some_and(|d| d < -step.max_travel)
                });
                if covered {
                    enclose(particle, index, &mut events);
                    continue;
                }
                particle.velocity = (particle.velocity + step.gravity * step.dt) * self.damping;
                let displacement = particle.velocity * step.dt;
                let hit = if targets.is_empty() {
                    None
                } else {
                    landing(particle.position, displacement)
                };
                if let Some(r) = refused.get() {
                    return Err(r);
                }
                if let Some((target, position, normal, time_in_step)) = hit {
                    events.landed.push(LandingEvent {
                        particle: index,
                        target,
                        position,
                        normal,
                        time_in_step,
                    });
                    let carried = held[target]
                        .motion
                        .map_or(Vec3Fix::ZERO, |m| velocity_at(m, position, step.dt));
                    let v = particle.velocity - carried;
                    particle.position = position;
                    particle.velocity = v - normal * v.dot(normal);
                    still_on = Some((target, carried));
                } else {
                    particle.position = particle.position + displacement;
                }
            }
            particle.age = particle.age + step.dt;
            if particle.age >= particle.lifetime {
                particle.alive = false;
                still_on = None;
                // one that died on its way to a place no longer arrives there
                if arrivals.last().is_some_and(|a| a.particle == index) {
                    arrivals.pop();
                }
                events.expired.push(HeldLoss {
                    particle: index,
                    mass: particle.mass,
                });
            }
            self.on_surface[index] = still_on.map(|(target, carried)| SurfaceRecord {
                target,
                age: particle.age,
                position: particle.position,
                carried,
                held: None,
            });
        }
        if let Some(r) = refused.get() {
            return Err(r);
        }
        let Some(scale) = step.scale else {
            return Ok(events);
        };
        self.join(
            step,
            scale,
            targets,
            held,
            &mut drops,
            arrivals,
            &mut events,
        );
        self.settle_drops(step, scale, targets, held, drops, &mut events);
        match refused.get() {
            Some(r) => Err(r),
            None => Ok(events),
        }
    }

    /// The arrivals of the step, one after the other in an order that does not depend on their slots
    #[allow(
        clippy::too_many_arguments,
        reason = "the step's constants and its three lists"
    )]
    fn join(
        &mut self,
        step: &Step<'_>,
        scale: Scale,
        targets: &[Checked<'_, '_>],
        held: &[HeldTarget<'_>],
        drops: &mut Vec<Drop>,
        mut arrivals: Vec<Arrival>,
        events: &mut HeldEvents,
    ) {
        arrivals.sort_by(|a, b| {
            let (p, q) = (&self.particles[a.particle], &self.particles[b.particle]);
            a.target
                .cmp(&b.target)
                .then_with(|| by_place(a.place, b.place))
                .then_with(|| p.mass.cmp(&q.mass))
                .then_with(|| (p.age, p.lifetime).cmp(&(q.age, q.lifetime)))
                .then_with(|| a.particle.cmp(&b.particle))
        });
        let reach = step.rule.reach();
        for a in arrivals {
            let target = &targets[a.target];
            let mut near: Vec<(Fix128, usize)> = drops
                .iter()
                .enumerate()
                .filter(|(_, d)| d.target == a.target)
                .map(|(i, d)| ((d.place - a.place).length(), i))
                .filter(|(far, _)| *far < reach)
                .collect();
            near.sort_by(|x, y| {
                x.0.cmp(&y.0)
                    .then_with(|| by_place(drops[x.1].place, drops[y.1].place))
            });
            let found = near
                .into_iter()
                .find(|&(_, i)| step.connected(target, a.place, drops[i].place, scale.foot));
            let holding = held[a.target].holding;
            let Some((_, i)) = found else {
                if drops.len() >= step.rule.max_held() {
                    step.let_go(&mut self.particles[a.particle], a.carried);
                    events.dripped.push(a.particle);
                    continue;
                }
                // a refused read is kept in the target and ends the step
                let Some((limit, basis)) = step.limit(target, holding, scale, a.place) else {
                    return;
                };
                drops.push(Drop {
                    target: a.target,
                    particle: a.particle,
                    place: a.place,
                    carried: a.carried,
                    state: HeldState {
                        normal: a.normal,
                        limit,
                        basis,
                    },
                    read: true,
                    joined: false,
                    fell: false,
                    new: true,
                });
                continue;
            };
            let drop = &mut drops[i];
            if !drop.read {
                let Some((limit, basis)) = step.limit(target, holding, scale, drop.place) else {
                    return;
                };
                (drop.state.limit, drop.state.basis) = (limit, basis);
                drop.read = true;
            }
            drop.joined = true;
            let given = self.particles[a.particle].mass;
            let mass = self.particles[drop.particle].mass + given;
            if mass > drop.state.limit && !drop.fell {
                let falls = HoldRule::falls(scale, drop.state.limit);
                let falling = &mut self.particles[drop.particle];
                falling.mass = falls;
                step.let_go(falling, drop.carried);
                falling.age = Fix128::ZERO;
                events.fallen.push(HeldFall {
                    particle: drop.particle,
                    mass: falls,
                    rest: Some(a.particle),
                });
                let rest = &mut self.particles[a.particle];
                rest.mass = mass - falls;
                rest.position = drop.place;
                (drop.particle, drop.fell, drop.new) = (a.particle, true, true);
            } else {
                self.particles[drop.particle].mass = mass;
                let gone = &mut self.particles[a.particle];
                gone.mass = Fix128::ZERO;
                gone.alive = false;
                events.joined.push(HeldJoin {
                    from: a.particle,
                    into: drop.particle,
                    mass: given,
                });
            }
        }
    }

    /// The drops after the arrivals: those above their limit fall whole, the others keep their record
    fn settle_drops(
        &mut self,
        step: &Step<'_>,
        scale: Scale,
        targets: &[Checked<'_, '_>],
        held: &[HeldTarget<'_>],
        drops: Vec<Drop>,
        events: &mut HeldEvents,
    ) {
        for mut drop in drops {
            let h = &held[drop.target];
            if !drop.read && (h.motion.is_some() || matches!(h.holding, Holding::Tip(_))) {
                let target = &targets[drop.target];
                let Some(read) = step.limit(target, h.holding, scale, drop.place) else {
                    return;
                };
                (drop.state.limit, drop.state.basis) = read;
            }
            let particle = &mut self.particles[drop.particle];
            if particle.mass > drop.state.limit && !drop.joined {
                step.let_go(particle, drop.carried);
                particle.age = Fix128::ZERO;
                events.fallen.push(HeldFall {
                    particle: drop.particle,
                    mass: particle.mass,
                    rest: None,
                });
                continue;
            }
            particle.velocity = Vec3Fix::ZERO;
            if drop.new {
                events.held.push(drop.particle);
            }
            self.on_surface[drop.particle] = Some(SurfaceRecord {
                target: drop.target,
                age: particle.age,
                position: particle.position,
                carried: drop.carried,
                held: Some(drop.state),
            });
        }
    }

    /// The drop that particle `index` is, `None` when it does not hang.
    #[must_use]
    pub fn held_drop(&self, index: usize) -> Option<HeldDrop> {
        let record = self.record(index)?;
        let state = record.held?;
        Some(HeldDrop {
            particle: index,
            target: record.target,
            place: record.position,
            normal: state.normal,
            mass: self.particles[index].mass,
            limit: state.limit,
            limit_basis: state.basis,
        })
    }

    /// The velocity of particle `index` in the room, `None` when it does not live: [`Particle::velocity`], and for one
    /// on a target that moved in the last [`Self::step_with_held_drops`] the velocity of its place added.
    #[must_use]
    pub fn room_velocity(&self, index: usize) -> Option<Vec3Fix> {
        let p = self.particles.get(index).filter(|p| p.alive)?;
        let carried = self.record(index).map_or(Vec3Fix::ZERO, |r| r.carried);
        Some(p.velocity + carried)
    }
}

/// The whole state, dead slots included, so that every index and [`ParticleSystem::state_digest`] stay: set back with
/// it, and with a copy of the caller's `rng`, the same calls give the same bits. A target that moves starts again from
/// where it was when the copy was made. The buffers a step works in are not copied.
impl Clone for ParticleSystem {
    fn clone(&self) -> Self {
        let mut copy = Self::new(self.max_particles, self.gravity);
        copy.clone_from(self);
        copy
    }

    fn clone_from(&mut self, source: &Self) {
        // every field by name: one added later does not compile until it is copied here or named as a buffer
        let Self {
            particles,
            emitters,
            gravity,
            damping,
            max_particles,
            on_surface,
            scratch_particles: _,
            scratch_emitters: _,
            scratch_on_surface: _,
            scratch_tokens: _,
        } = source;
        self.particles.clone_from(particles);
        self.emitters.clone_from(emitters);
        self.gravity = *gravity;
        self.damping = *damping;
        self.max_particles = *max_particles;
        self.on_surface.clone_from(on_surface);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sdf_collider::ClosureSdf;

    /// a box of 40 x 10 x 40 mm with its middle at `x`, the normal from the largest of its excesses
    fn slab(x: f32) -> ClosureSdf {
        const HALF: [f32; 3] = [0.02, 0.005, 0.02];
        let q = move |p: [f32; 3]| {
            let p = [p[0] - x, p[1], p[2]];
            core::array::from_fn::<f32, 3, _>(|a| p[a].abs() - HALF[a])
        };
        ClosureSdf::new(
            move |x, y, z| {
                let q = q([x, y, z]);
                let out: f32 = q.iter().map(|c| c.max(0.0)).map(|c| c * c).sum();
                out.sqrt() + q[0].max(q[1]).max(q[2]).min(0.0)
            },
            move |px, y, z| {
                let q = q([px, y, z]);
                let side = [px - x, y, z].map(f32::signum);
                let out = q.map(|c| c.max(0.0));
                let l = out.iter().map(|c| c * c).sum::<f32>().sqrt();
                if l > 0.0 {
                    return (
                        side[0] * out[0] / l,
                        side[1] * out[1] / l,
                        side[2] * out[2] / l,
                    );
                }
                let most = if q[1] >= q[0] && q[1] >= q[2] {
                    1
                } else if q[0] >= q[2] {
                    0
                } else {
                    2
                };
                let mut n = [0.0; 3];
                n[most] = side[most];
                (n[0], n[1], n[2])
            },
        )
    }

    fn water() -> HoldRule {
        HoldRule::new(
            Fix128::from_ratio(728, 10_000),
            Fix128::from_int(998),
            Fix128::from_ratio(1, 2),
            Fix128::from_ratio(1, 5),
            Fix128::from_ratio(8, 1000),
            64,
        )
        .expect("water at 60 degrees")
    }

    struct Rain {
        sys: ParticleSystem,
        rng: DeterministicRng,
    }

    impl Rain {
        fn new() -> Self {
            let g = Vec3Fix::new(Fix128::ZERO, Fix128::from_ratio(-981, 100), Fix128::ZERO);
            Self {
                sys: ParticleSystem::new(4096, g),
                rng: DeterministicRng::new(3),
            }
        }

        /// a drop of 20 mg, 1 mm above the slab at `x`, `z` (mm), moving sideways at `v` (mm/s)
        fn add(&mut self, x: i64, z: i64, v: i64, lifetime: i64) -> usize {
            let mm = |a: i64| Fix128::from_ratio(a, 1000);
            self.sys.particles.push(Particle::new(
                Vec3Fix::new(mm(x), mm(6), mm(z)),
                Vec3Fix::new(mm(v), Fix128::ZERO, mm(v / 3)),
                Fix128::from_ratio(lifetime, 10),
                Fix128::from_ratio(2, 100_000),
            ));
            self.sys.particles.len() - 1
        }

        fn step(&mut self, field: &ClosureSdf, held: HeldTarget<'_>) -> HeldEvents {
            self.try_step(&[LandingTarget::Field(field)], &[held], &water())
                .expect("nothing is refused")
        }

        fn try_step(
            &mut self,
            targets: &[LandingTarget<'_>],
            held: &[HeldTarget<'_>],
            rule: &HoldRule,
        ) -> Result<HeldEvents, HoldRefusal> {
            let run_off = RunOff {
                drag: Fix128::from_int(30),
                drip_cos: Fix128::from_ratio(1, 2),
            };
            let (dt, travel) = (Fix128::from_ratio(1, 60), Fix128::from_ratio(1, 100));
            self.sys
                .step_with_held_drops(dt, &mut self.rng, targets, held, travel, run_off, rule)
        }

        fn alive(&self) -> Fix128 {
            let alive = self.sys.particles.iter().filter(|p| p.alive);
            alive.fold(Fix128::ZERO, |a, p| a + p.mass)
        }

        fn hanging(&self) -> Vec<usize> {
            (0..self.sys.particles.len())
                .filter(|&i| self.sys.held_drop(i).is_some())
                .collect()
        }
    }

    const FIELD: HeldTarget<'static> = HeldTarget {
        holding: Holding::Field,
        motion: None,
    };

    /// Rain on a level slab: it runs over the edges, hangs below, grows and falls; no bit of its mass is lost, and a
    /// copy taken half way goes on with the same bits.
    #[test]
    fn rain_on_a_slab_hangs_below_it_and_falls() {
        let field = slab(0.0);
        let mut rain = Rain::new();
        let mut given = Fix128::ZERO;
        let mut gone = Fix128::ZERO;
        let mut seen = [0_usize; 5];
        let mut copy = None;
        for t in 0..900_i64 {
            if t % 3 == 0 && t < 600 {
                // 7 mm from the edge at 300 mm/s: it runs over one side or the other
                let side = 1 - t % 2 * 2;
                let i = rain.add(side * 13, (t * 7) % 30 - 15, side * 300, 10_000);
                given = given + rain.sys.particles[i].mass;
            }
            let e = rain.step(&field, FIELD);
            for f in &e.fallen {
                assert_eq!(rain.sys.particles[f.particle].mass, f.mass);
                assert!(rain.sys.held_drop(f.particle).is_none());
            }
            for (n, k) in seen.iter_mut().zip([
                e.landed.len(),
                e.held.len(),
                e.joined.len(),
                e.fallen.len(),
                e.expired.len(),
            ]) {
                *n += k;
            }
            gone = e.expired.iter().fold(gone, |a, l| a + l.mass);
            assert_eq!(rain.alive() + gone, given, "step {t}");
            if t == 700 {
                copy = Some((rain.sys.clone(), rain.rng.clone()));
            }
        }
        let [landed, held, joined, fallen, _] = seen;
        assert!(
            landed >= 200 && held > 0 && joined > 0 && fallen > 0,
            "{seen:?}"
        );
        for i in rain.hanging() {
            let d = rain.sys.held_drop(i).expect("it hangs");
            assert!(d.mass <= d.limit && d.normal.y < Fix128::ZERO);
            assert_eq!(
                (d.target, d.mass),
                (0, rain.sys.particles[i].mass),
                "drop {i}"
            );
        }
        let (sys, rng) = copy.expect("a copy was taken");
        let mut again = Rain { sys, rng };
        for _ in 701..900 {
            again.step(&field, FIELD);
        }
        assert_eq!(
            again.sys.state_digest(&again.rng),
            rain.sys.state_digest(&rain.rng)
        );
    }

    /// A slab that moves takes its drops along; where its surface is gone they are free, and where the motion is wrong
    /// they are taken out with their mass in the report.
    #[test]
    fn a_moving_slab_takes_its_drops_along() {
        let still = slab(0.0);
        let mut rain = Rain::new();
        for k in 0..4 {
            // each over 5 mm from a corner of the slab, where less can hang
            rain.add(13, -16 + 9 * k, 300, 10_000);
        }
        for _ in 0..600 {
            rain.step(&still, FIELD);
        }
        let hanging = rain.hanging();
        assert_eq!(hanging.len(), 4, "9 mm apart, the reach is 8 mm");
        let before: Vec<Vec3Fix> = hanging
            .iter()
            .map(|&i| rain.sys.particles[i].position)
            .collect();
        let along = Vec3Fix::new(Fix128::from_ratio(1, 1024), Fix128::ZERO, Fix128::ZERO);
        let motion = |p: Vec3Fix| Carried::To(p + along);
        let held = HeldTarget {
            holding: Holding::Field,
            motion: Some(&motion),
        };
        rain.step(&slab(1.0 / 1024.0), held);
        assert_eq!(rain.hanging(), hanging);
        // the place is settled on the field again, within the landing's tolerance
        let near = Fix128::from_ratio(1, 1_000_000);
        for (&i, b) in hanging.iter().zip(&before) {
            assert!((rain.sys.particles[i].position - *b - along).length() < near);
            let v = rain.sys.room_velocity(i).expect("it lives");
            assert!((v - along * Fix128::from_int(60)).length() < near);
        }
        assert!(format!("{held:?}").contains("moves: true"));

        // the drops hang at an edge: 4 mm up and 4 mm in is inside the slab, farther than a drop is wide
        let mut wrong = Rain {
            sys: rain.sys.clone(),
            rng: rain.rng.clone(),
        };
        let deep = Fix128::from_ratio(4, 1000);
        let inward = Vec3Fix::new(-deep, deep, Fix128::ZERO);
        let into = |p: Vec3Fix| Carried::To(p + inward);
        let total = wrong.alive();
        let e = wrong.step(
            &slab(1.0 / 1024.0),
            HeldTarget {
                holding: Holding::Field,
                motion: Some(&into),
            },
        );
        let out: Vec<usize> = e.enclosed.iter().map(|l| l.particle).collect();
        assert_eq!(out, hanging);
        let lost = e.enclosed.iter().fold(Fix128::ZERO, |a, l| a + l.mass);
        assert_eq!(wrong.alive() + lost, total);

        let torn = |_: Vec3Fix| Carried::Gone;
        let e = rain.step(
            &slab(1.0 / 1024.0),
            HeldTarget {
                holding: Holding::Field,
                motion: Some(&torn),
            },
        );
        assert_eq!(e.set_free, hanging);
        assert!(rain.hanging().is_empty());
    }

    /// Without holding the drops of an old age die, and one on a dripping target runs and drips.
    #[test]
    fn a_dripping_slab_holds_nothing_and_age_is_reported() {
        let field = slab(0.0);
        let mut rain = Rain::new();
        let old = rain.add(0, 0, 0, 1);
        // at 2 m/s its step ends over 10 mm beyond the edge: slower, it would be put back on the edge and stop there
        rain.add(-3, 0, 2000, 10_000);
        let (mut dripped, mut expired) = (0, Vec::new());
        for _ in 0..300 {
            let e = rain.step(&field, HeldTarget::default());
            assert!(e.held.is_empty() && e.fallen.is_empty());
            dripped += e.dripped.len();
            expired.extend(e.expired.iter().map(|l| l.particle));
        }
        assert_eq!((dripped, expired), (1, vec![old]));
        assert!(rain.sys.room_velocity(old).is_none());
    }

    /// A drop on a declared tip that is over the limit with nothing to join it falls whole; past the allowed number a
    /// parcel drips.
    #[test]
    fn a_tip_and_the_allowed_number() {
        let field = slab(0.0);
        let mut rain = Rain::new();
        rain.add(13, 0, 300, 10_000);
        for _ in 0..300 {
            rain.step(&field, FIELD);
        }
        let i = rain.hanging()[0];
        let tip = HeldTarget {
            holding: Holding::Tip(Fix128::from_ratio(2, 1000)),
            motion: None,
        };
        rain.step(&field, tip);
        let drop = rain.sys.held_drop(i).expect("20 mg hang on a tip of 2 mm");
        assert_eq!(drop.limit_basis, LimitBasis::Tip);
        rain.sys.particles[i].mass = drop.limit + drop.limit;
        let e = rain.step(&field, tip);
        assert_eq!((e.fallen.len(), e.fallen[0].rest), (1, None));

        let mut none = Rain::new();
        none.add(13, 0, 300, 10_000);
        let rule = HoldRule::new(
            Fix128::from_ratio(728, 10_000),
            Fix128::from_int(998),
            Fix128::from_ratio(1, 2),
            Fix128::from_ratio(1, 5),
            Fix128::from_ratio(8, 1000),
            0,
        )
        .expect("a rule that holds no drop");
        let mut dripped = 0;
        for _ in 0..300 {
            let e = none
                .try_step(&[LandingTarget::Field(&field)], &[FIELD], &rule)
                .expect("nothing is refused");
            assert!(e.held.is_empty());
            dripped += e.dripped.len();
        }
        assert_eq!(dripped, 1);
    }

    /// Every refusal of a step names its reason and moves nothing.
    #[test]
    fn a_refused_step_moves_nothing() {
        let field = slab(0.0);
        let mut rain = Rain::new();
        rain.add(0, 0, 0, 10);
        let before = rain.sys.state_digest(&rain.rng);
        let targets = [LandingTarget::Field(&field)];
        let tip = HeldTarget {
            holding: Holding::Tip(Fix128::ONE),
            motion: None,
        };
        let cases = [
            (rain.try_step(&targets, &[], &water()), HoldRefusal::Targets),
            (
                rain.try_step(&targets, &[tip], &water()),
                HoldRefusal::Tip(0),
            ),
        ];
        for (got, want) in cases {
            assert_eq!(got, Err(want));
        }
        assert_eq!(rain.sys.state_digest(&rain.rng), before);
        rain.sys.gravity = Vec3Fix::ZERO;
        assert_eq!(
            rain.try_step(&targets, &[FIELD], &water()),
            Err(HoldRefusal::Gravity)
        );
    }
}
