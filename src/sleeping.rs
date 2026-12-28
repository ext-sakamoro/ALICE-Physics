//! Sleeping and Island Management
//!
//! Puts low-energy bodies to sleep and groups connected bodies into islands.
//!
//! # MODEL
//!
//! - **Equations.** A body is idle at a step when `|v| < linear_threshold` and
//!   `|ω| < angular_threshold`, for every velocity the number format holds (a length beyond
//!   it is not idle); its idle time is the sum of the steps' `dt` while idle and
//!   restarts at 0 otherwise. Bodies joined by a joint (static anchors included) form an
//!   island, rebuilt at every step. An island sleeps or wakes as a whole: it sleeps at the end
//!   of a step when every member that is not static has an idle time within half a step of
//!   `time_to_sleep`, and a sleeping member is not moved by the step (it ends the step in the
//!   state it started it in). An island that holds an elastic joint (a spring) must in
//!   addition end the step in a state it already ended a step in within the last
//!   [`ORBIT_WINDOW`] = 256 steps, compared bit for bit (the state: the members' position,
//!   velocity, rotation and angular velocity, and the cached impulses of their contacts and
//!   distance constraints; the record holds only steps at which the velocity rule held and
//!   restarts when it does not). The hash of a state only finds a candidate. Such an island
//!   wakes as a whole at the next step head when anything its step reads changed since it
//!   fell asleep: the step width, the solver or sleep configuration, a member's mass,
//!   material, collider or filter, the island's joints and distance constraints, force
//!   fields, static or SDF colliders, participants' state, field values, or its held state
//!   (an impulse, a moved body). A sleeper is not integrated and its velocities are derived
//!   from its pose change, so a step that does not move it leaves it at rest where it was
//!   (the velocity it fell asleep with, below the thresholds, is dropped at its first asleep
//!   step, as is an impulse given between steps without waking it). A step's joint solve
//!   and contacts can change it: a member of an island frozen on a recurrence is put back where
//!   the step started it, any other sleeper the step moved wakes its island and keeps the
//!   move; a sleeper the step did not move ends it at rest (its velocities derived from its
//!   unmoved pose).
//! - **Units.** Time and `time_to_sleep` in s, speeds in m/s and rad/s, positions in m.
//! - **Conservation.** Sleeping conserves nothing by itself: it freezes a state. A body
//!   that sleeps at rest under the velocity rule keeps the kinetic energy below the
//!   thresholds it had (at most `m |v|² / 2` with `|v| < linear_threshold`). A spring-held
//!   body is frozen on its late orbit, so its distance from the spring's rest is at most the
//!   orbit's amplitude (the table below) and the spring's force on it is at most
//!   `k × amplitude`.
//! - **Range.** The recurrence is found for an orbit of period at most 256 steps. The late
//!   orbit of a spring in `Q64.64` has a period equal to the step rate in steps per second
//!   or one of its divisors (measured: 60 at `1/60 s`, 100 at `1/100 s`, 37 at `1/37 s`,
//!   257 at `1/257 s`, 1000 at `1/1000 s`; 80 at `1/240 s`, 75 at `1/300 s`), so the window
//!   covers step rates up to 256 Hz. Above that an island with a spring may never sleep: it
//!   keeps being solved, by design, not an error. The record costs per elastic island at
//!   most 256 states of `208 B` per member plus its contacts (two members: about 106 KiB),
//!   and is saved in the world snapshot and the rollback state blob, so a restored world
//!   falls asleep at the same step as the original.
//! - **Approximations.** The thresholds are a cut-off, not a model of rest; a body creeping
//!   below them under the velocity rule is frozen where it is (only islands with a spring are
//!   held to the recurrence rule). Callbacks (pre-solve hooks, contact modifiers) are code
//!   and are not part of the inputs an elastic island compares: a callback that changes its
//!   output does not wake it.
//! - **Validation.** `tests/analytic_sleep_spring_creep.rs::a_spring_held_body_stays_at_its_place_with_sleep_off::a_spring_held_body_stays_at_its_place_with_sleep_on::a_sleeper_jointed_to_a_moving_body_wakes_with_it::an_orbit_longer_than_the_window_never_sleeps::a_restored_world_snapshot_falls_asleep_with_the_original::a_rolled_back_world_falls_asleep_with_the_original::a_sleeping_orbit_wakes_when_its_inputs_change::a_sleeper_the_step_moves_wakes_and_keeps_the_move::a_contact_wakes_a_sleeper_and_its_tiny_velocity_survives::a_sleeper_asleep_through_a_step_ends_it_at_rest`
//!   (in order: a spring-held body stays within
//!   the backward Euler bound of its place with sleeping on as off; a sleeper jointed to a
//!   moving kinematic body moves as with sleeping off; an orbit longer than the window never
//!   sleeps while one within it does; a restored snapshot and a rolled-back state fall asleep
//!   at the original's step and place; a change of gravity, stiffness or an impulse wakes a
//!   sleeping orbit at the next step). Measured time to sleep and frozen error of a
//!   critically damped spring-held body (`dt = 1/60 s`, 8 substeps, released 2 m from its
//!   place):
//!
//!   | `ω` (rad/s) | asleep at frame | time | frozen distance from the place |
//!   |---|---|---|---|
//!   | 0.6 | 5748 | 95.8 s | 1.8e-13 m |
//!   | 6 | 543 | 9.05 s | 2.2e-15 m |
//!   | 60 | 132 | 2.2 s | 0 |
//!
//!   (the ignored measurement of the time to sleep in the same file prints these; at `ω` 60 the orbit is reached at frame 115 and the velocity rule's one
//!   second holds the sleep to frame 132.)
//! - **Tiers.** L0 only.
//!
//! The rule is in time: a body sleeps at the first step whose accumulated idle time
//! reaches [`SleepConfig::time_to_sleep`] within half a step
//! (`idle + dt / 2 >= time_to_sleep`), so the sleep step is a function of elapsed seconds,
//! not of the step count. Closed form for a fixed step `dt`: the smallest integer `k` with
//! `(2k + 1)·dt >= 2·time_to_sleep`.
//!
//! # MODEL
//!
//! **Equations.** Idle time per body: `idle += dt` while `|v| < linear_threshold` and
//! `|ω| < angular_threshold`, else `idle = 0`; asleep when `idle + dt / 2 >= time_to_sleep`.
//! Closed form at a fixed step `dt`: the first `k` with `(2k + 1)·dt >= 2·time_to_sleep`.
//!
//! **Units.** `time_to_sleep` and `idle` in s, thresholds in m/s and rad/s, all `Fix128`.
//!
//! **Conservation.** A sleeping body is frozen exactly (no integration, no creep): its
//! momentum and energy are held, not dissipated; waking restores integration with the
//! held velocity. Sleep is a scheduling rule, not a physical law.
//!
//! **Valid range.** Any positive `dt`; `idle` saturates at the `Fix128` maximum instead of
//! wrapping. A `time_to_sleep` of 0 sleeps every idle body at once; negative values are
//! not meaningful and are not clamped (set the configuration from validated values).
//!
//! **Approximations.** The speed thresholds and the idle time are heuristics chosen per
//! scene: a body that should keep moving slowly below the threshold (viscous settling,
//! creep) is stopped early. A sleeping body is woken by a contact, a joint, an applied
//! impulse or force, or a configuration change, not by a force it would have felt while
//! asleep (a slowly growing field does not wake it until it acts on the body).
//!
//! **Validation.** `tests/analytic_sleep_by_time.rs` (closed-form step at six step sizes
//! and two rules, mixed steps, the pinned four-sphere scene, speeds up to the end of the
//! range), `tests/sleep_skip.rs`,
//! `tests/wm08_state_coverage.rs` (idle time in the rollback blob).
//!
//! **Tiers.** L0 only: the rule is the same at every precision tier of the bodies it
//! freezes.
//!
//! # Islands
//!
//! Connected components of bodies (via joints/contacts) are grouped into islands.
//! If all bodies in an island are sleeping, the entire island sleeps.

use crate::math::Fix128;
use crate::solver::RigidBody;

#[cfg(not(feature = "std"))]
use alloc::vec;
#[cfg(not(feature = "std"))]
use alloc::vec::Vec;

/// Sleep state for a body
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SleepState {
    /// Body is fully active
    Awake,
    /// Body is sleeping (skipped in simulation)
    Sleeping,
}

/// Per-body sleep tracking data
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SleepData {
    /// Current sleep state
    pub state: SleepState,
    /// Time spent below the velocity thresholds without interruption, in
    /// seconds (the sum of the steps' `dt` while idle)
    pub idle_time: Fix128,
}

impl SleepData {
    /// Create new awake sleep data
    #[must_use]
    pub const fn new() -> Self {
        Self {
            state: SleepState::Awake,
            idle_time: Fix128::ZERO,
        }
    }

    /// Check if this body is currently sleeping
    #[inline]
    #[must_use]
    pub fn is_sleeping(&self) -> bool {
        self.state == SleepState::Sleeping
    }

    /// Wake up this body
    #[inline]
    pub fn wake(&mut self) {
        self.state = SleepState::Awake;
        self.idle_time = Fix128::ZERO;
    }
}

impl Default for SleepData {
    fn default() -> Self {
        Self::new()
    }
}

/// Configuration for the sleeping system
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SleepConfig {
    /// Linear velocity threshold below which a body is considered idle
    pub linear_threshold: Fix128,
    /// Angular velocity threshold below which a body is considered idle
    pub angular_threshold: Fix128,
    /// Idle time, in seconds, after which a body is put to sleep: the body
    /// sleeps at the first step whose accumulated idle time reaches this value
    /// within half a step (`idle_time + dt / 2 >= time_to_sleep`), so a world
    /// stepped at `dt` sleeps after `round(time_to_sleep / dt)` idle steps
    /// whatever `dt` is (60 steps at 1/60 s for the default of 1 s, 3000 at
    /// 1/3000 s). Before 4.0.0 this was a step count (`frames_to_sleep`).
    pub time_to_sleep: Fix128,
}

impl Default for SleepConfig {
    fn default() -> Self {
        Self {
            linear_threshold: Fix128::from_ratio(1, 100), // 0.01 m/s
            angular_threshold: Fix128::from_ratio(1, 100), // 0.01 rad/s
            time_to_sleep: Fix128::ONE,                   // 1 second of idle time
        }
    }
}

/// Island: a group of connected bodies
#[derive(Clone, Debug)]
pub struct Island {
    /// Body indices in this island
    pub bodies: Vec<usize>,
    /// Whether all bodies in the island are sleeping
    pub all_sleeping: bool,
}

/// The number of end-of-step states an island holding an elastic joint keeps for the
/// recurrence rule (see [`crate::solver::PhysicsWorld`]'s sleep rules and the MODEL section
/// of this module): an orbit whose period is at most this many steps is recognised.
///
/// 256 covers the period measured for a spring-held body in `Q64.64` (60 steps at
/// `dt = 1/60 s`, 8 substeps, for `ω` from 0.6 to 60 rad/s) four times over; an orbit with
/// a longer period is never recognised and its island never sleeps.
pub const ORBIT_WINDOW: usize = 256;

/// The recent end-of-step states of one island that holds an elastic joint (the recurrence
/// rule of [`crate::solver::PhysicsWorld`]'s sleep).
#[derive(Clone, Debug, PartialEq, Eq, Default)]
pub struct IslandOrbit {
    /// The island's bodies, ascending (the first is the island's key)
    pub members: Vec<usize>,
    /// Everything the island's step reads that the step itself does not change (the step
    /// width, the solver and sleep configuration, the members' mass, material and
    /// collider data, the island's joints, force fields, static and SDF colliders,
    /// participants' state and field values), as bytes: a change empties `states` and
    /// wakes the island
    pub inputs: Vec<u8>,
    /// Whether the island fell asleep on a recurrence and is held at `states`' last entry
    pub asleep: bool,
    /// The end-of-step states (the members' position, velocity, rotation and angular
    /// velocity, and the cached impulses of the contacts and distance constraints they take
    /// part in), oldest first, at most [`ORBIT_WINDOW`]
    pub states: Vec<Vec<u8>>,
    /// FNV-1a 64 of each entry of `states`: a lookup key only, every hit is confirmed by
    /// comparing the bytes
    pub(crate) hashes: Vec<u64>,
}

impl IslandOrbit {
    /// FNV-1a 64 of `bytes`
    #[must_use]
    pub(crate) fn hash(bytes: &[u8]) -> u64 {
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        for &b in bytes {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
        h
    }

    /// Whether `state` equals one of the kept states bit for bit (found through its hash)
    #[must_use]
    pub fn recurs(&self, state: &[u8]) -> bool {
        let h = Self::hash(state);
        self.hashes
            .iter()
            .zip(&self.states)
            .any(|(&k, s)| k == h && s.as_slice() == state)
    }

    /// Keep `state` as the newest entry, dropping the oldest beyond [`ORBIT_WINDOW`]
    pub fn push(&mut self, state: Vec<u8>) {
        self.hashes.push(Self::hash(&state));
        self.states.push(state);
        if self.states.len() > ORBIT_WINDOW {
            self.states.remove(0);
            self.hashes.remove(0);
        }
    }

    /// Rebuild the hashes from `states` (after a restore)
    pub(crate) fn rehash(&mut self) {
        self.hashes = self.states.iter().map(|s| Self::hash(s)).collect();
    }
}

/// Island manager using Union-Find (disjoint set)
pub struct IslandManager {
    /// Parent array for union-find
    parent: Vec<usize>,
    /// Rank for union by rank
    rank: Vec<u32>,
    /// Sleep data per body
    pub sleep_data: Vec<SleepData>,
    /// Sleep configuration
    pub config: SleepConfig,
    /// The recurrence records of the islands that hold an elastic joint, by ascending first
    /// member
    pub orbits: Vec<IslandOrbit>,
}

impl IslandManager {
    /// Create a new island manager for `num_bodies` bodies
    #[must_use]
    pub fn new(num_bodies: usize, config: SleepConfig) -> Self {
        let mut parent = Vec::with_capacity(num_bodies);
        let rank = vec![0u32; num_bodies];
        let sleep_data = vec![SleepData::new(); num_bodies];
        for i in 0..num_bodies {
            parent.push(i);
        }
        Self {
            parent,
            rank,
            sleep_data,
            config,
            orbits: Vec::new(),
        }
    }

    /// Resize to accommodate more bodies
    pub fn resize(&mut self, num_bodies: usize) {
        while self.parent.len() < num_bodies {
            let idx = self.parent.len();
            self.parent.push(idx);
            self.rank.push(0);
            self.sleep_data.push(SleepData::new());
        }
    }

    /// Reset all unions (call before rebuilding islands)
    pub fn reset_unions(&mut self) {
        for i in 0..self.parent.len() {
            self.parent[i] = i;
            self.rank[i] = 0;
        }
    }

    /// Find root with path compression
    pub fn find(&mut self, mut x: usize) -> usize {
        while self.parent[x] != x {
            self.parent[x] = self.parent[self.parent[x]]; // Path halving
            x = self.parent[x];
        }
        x
    }

    /// Union two bodies into the same island
    pub fn union(&mut self, a: usize, b: usize) {
        let ra = self.find(a);
        let rb = self.find(b);
        if ra == rb {
            return;
        }
        // Union by rank
        match self.rank[ra].cmp(&self.rank[rb]) {
            core::cmp::Ordering::Less => self.parent[ra] = rb,
            core::cmp::Ordering::Greater => self.parent[rb] = ra,
            core::cmp::Ordering::Equal => {
                self.parent[rb] = ra;
                self.rank[ra] += 1;
            }
        }
    }

    /// Build islands from current union-find state
    pub fn build_islands(&mut self) -> Vec<Island> {
        let n = self.parent.len();
        let mut island_map: Vec<Option<usize>> = vec![None; n];
        let mut islands: Vec<Island> = Vec::new();

        for i in 0..n {
            let root = self.find(i);
            let island_idx = island_map[root].unwrap_or_else(|| {
                let idx = islands.len();
                island_map[root] = Some(idx);
                islands.push(Island {
                    bodies: Vec::new(),
                    all_sleeping: true,
                });
                idx
            });
            islands[island_idx].bodies.push(i);
            if !self.sleep_data[i].is_sleeping() {
                islands[island_idx].all_sleeping = false;
            }
        }

        islands
    }

    /// Update sleep states based on current velocities, after a step of `dt`
    /// (the idle time of an idle body grows by `dt`).
    pub fn update_sleep(&mut self, bodies: &[RigidBody], dt: Fix128) {
        for (i, body) in bodies.iter().enumerate() {
            if i >= self.sleep_data.len() {
                break;
            }
            self.update_sleep_body(i, body, dt);
        }
    }

    /// [`Self::update_sleep`] for one body (`i` must be in range).
    pub(crate) fn update_sleep_body(&mut self, i: usize, body: &RigidBody, dt: Fix128) {
        // Static bodies are always "sleeping"
        if body.is_static() {
            self.sleep_data[i].state = SleepState::Sleeping;
            return;
        }

        // A speed whose square leaves the range is far above any threshold; the
        // plain length would wrap to a small number there.
        let below =
            |v: Vec3Fix, limit: Fix128| v.checked_length_scaled().is_some_and(|s| s < limit);
        let is_idle = below(body.velocity, self.config.linear_threshold)
            && below(body.angular_velocity, self.config.angular_threshold);

        if is_idle {
            self.mark_idle(i, dt);
        } else {
            self.sleep_data[i].state = SleepState::Awake;
            self.sleep_data[i].idle_time = Fix128::ZERO;
        }
    }

    /// [`Self::update_sleep_body`] for a body already known to be idle (or
    /// static when `is_static`), without looking at its velocity.
    pub(crate) fn update_sleep_idle(&mut self, i: usize, is_static: bool, dt: Fix128) {
        if is_static {
            self.sleep_data[i].state = SleepState::Sleeping;
        } else {
            self.mark_idle(i, dt);
        }
    }

    /// One more step of `dt` idle: the body sleeps once its idle time reaches
    /// [`SleepConfig::time_to_sleep`] within half a step. The sum saturates at
    /// the end of the range instead of wrapping (a body idle for 2⁶³ seconds).
    #[inline]
    fn mark_idle(&mut self, i: usize, dt: Fix128) {
        let end = Fix128 {
            hi: i64::MAX,
            lo: u64::MAX,
        };
        let idle = self.sleep_data[i].idle_time.checked_add(dt).unwrap_or(end);
        self.sleep_data[i].idle_time = idle;
        let reached = idle
            .checked_add(dt.half())
            .is_none_or(|t| t >= self.config.time_to_sleep);
        if reached {
            self.sleep_data[i].state = SleepState::Sleeping;
        }
    }

    /// Wake up a body and all bodies in its island
    pub fn wake_island(&mut self, body_index: usize) {
        let root = self.find(body_index);
        for i in 0..self.parent.len() {
            if self.find(i) == root {
                self.sleep_data[i].wake();
            }
        }
    }

    /// Wake the islands of every body in `bodies` in one pass over the bodies (indices past the
    /// last body are ignored); the same as [`Self::wake_island`] for each, without its cost per body
    pub fn wake_islands(&mut self, bodies: &[usize]) {
        let n = self.parent.len();
        let mut root = vec![false; n];
        for &b in bodies {
            if b < n {
                let r = self.find(b);
                root[r] = true;
            }
        }
        for i in 0..n {
            if root[self.find(i)] {
                self.sleep_data[i].wake();
            }
        }
    }

    /// Wake up a single body
    #[inline]
    pub fn wake_body(&mut self, body_index: usize) {
        if body_index < self.sleep_data.len() {
            self.sleep_data[body_index].wake();
        }
    }

    /// Check if a body is sleeping
    #[inline]
    pub fn is_sleeping(&self, body_index: usize) -> bool {
        self.sleep_data
            .get(body_index)
            .is_some_and(SleepData::is_sleeping)
    }

    /// Get the number of sleeping bodies
    #[must_use]
    pub fn sleeping_count(&self) -> usize {
        self.sleep_data.iter().filter(|d| d.is_sleeping()).count()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::Vec3Fix;

    #[test]
    fn test_union_find() {
        let config = SleepConfig::default();
        let mut mgr = IslandManager::new(5, config);

        mgr.union(0, 1);
        mgr.union(2, 3);

        assert_eq!(mgr.find(0), mgr.find(1));
        assert_ne!(mgr.find(0), mgr.find(2));
        assert_eq!(mgr.find(2), mgr.find(3));
    }

    #[test]
    fn test_build_islands() {
        let config = SleepConfig::default();
        let mut mgr = IslandManager::new(5, config);

        mgr.union(0, 1);
        mgr.union(2, 3);
        // Body 4 is alone

        let islands = mgr.build_islands();
        assert_eq!(islands.len(), 3, "Should have 3 islands");

        let total_bodies: usize = islands.iter().map(|i| i.bodies.len()).sum();
        assert_eq!(total_bodies, 5);
    }

    #[test]
    fn test_sleep_after_threshold() {
        let config = SleepConfig {
            time_to_sleep: Fix128::from_int(3),
            ..Default::default()
        };
        let mut mgr = IslandManager::new(1, config);

        let still_body = RigidBody::new_static(Vec3Fix::ZERO);
        let bodies = [still_body];

        // Should become sleeping after 3 frames
        for _ in 0..3 {
            mgr.update_sleep(&bodies, Fix128::ONE);
        }

        assert!(mgr.is_sleeping(0));
    }

    #[test]
    fn test_wake_on_motion() {
        let config = SleepConfig {
            linear_threshold: Fix128::from_ratio(1, 100),
            time_to_sleep: Fix128::from_int(2),
            ..Default::default()
        };
        let mut mgr = IslandManager::new(1, config);

        // Put to sleep
        let still_body = RigidBody::new(Vec3Fix::ZERO, Fix128::ONE);
        mgr.update_sleep(&[still_body], Fix128::ONE);
        mgr.update_sleep(&[still_body], Fix128::ONE);
        assert!(mgr.is_sleeping(0));

        // Moving body should wake up
        let mut moving_body = RigidBody::new(Vec3Fix::ZERO, Fix128::ONE);
        moving_body.velocity = Vec3Fix::from_int(10, 0, 0);
        mgr.update_sleep(&[moving_body], Fix128::ONE);
        assert!(!mgr.is_sleeping(0));
    }

    #[test]
    fn test_wake_island() {
        let config = SleepConfig::default();
        let mut mgr = IslandManager::new(3, config);

        // Put all to sleep
        for d in &mut mgr.sleep_data {
            d.state = SleepState::Sleeping;
        }

        mgr.union(0, 1);

        // Wake body 0 => should wake body 1 too (same island)
        mgr.wake_island(0);

        assert!(!mgr.is_sleeping(0));
        assert!(!mgr.is_sleeping(1));
        assert!(mgr.is_sleeping(2)); // Different island, still sleeping
    }

    #[test]
    fn wake_islands_matches_wake_island_per_body() {
        // Islands {0,1} {2,3} {4} {5}, every body asleep
        let asleep = || {
            let mut mgr = IslandManager::new(6, SleepConfig::default());
            for d in &mut mgr.sleep_data {
                d.state = SleepState::Sleeping;
            }
            mgr.union(0, 1);
            mgr.union(2, 3);
            mgr
        };
        let mut batch = asleep();
        let mut single = asleep();

        // 99 is past the last body and is ignored
        batch.wake_islands(&[1, 4, 99]);
        single.wake_island(1);
        single.wake_island(4);

        let awake: Vec<bool> = (0..6).map(|i| !batch.is_sleeping(i)).collect();
        assert_eq!(awake, vec![true, true, false, false, true, false]);
        for i in 0..6 {
            assert_eq!(batch.is_sleeping(i), single.is_sleeping(i), "body {i}");
        }
    }

    #[test]
    fn wake_islands_with_no_bodies_wakes_nothing() {
        let mut mgr = IslandManager::new(3, SleepConfig::default());
        for d in &mut mgr.sleep_data {
            d.state = SleepState::Sleeping;
        }
        mgr.union(0, 2);
        mgr.wake_islands(&[]);
        assert_eq!(mgr.sleeping_count(), 3);
    }

    #[test]
    fn test_resize() {
        let config = SleepConfig::default();
        let mut mgr = IslandManager::new(2, config);
        mgr.resize(5);

        assert_eq!(mgr.parent.len(), 5);
        assert_eq!(mgr.sleep_data.len(), 5);
    }

    #[test]
    fn test_sleeping_count() {
        let config = SleepConfig::default();
        let mut mgr = IslandManager::new(5, config);

        mgr.sleep_data[0].state = SleepState::Sleeping;
        mgr.sleep_data[2].state = SleepState::Sleeping;
        mgr.sleep_data[4].state = SleepState::Sleeping;

        assert_eq!(mgr.sleeping_count(), 3);
    }
}

// The sleep oracles (sleep by time, the spring creep) compile as lib tests too, so the
// island sleep paths count in the `--lib` coverage.
#[cfg(test)]
#[path = "../tests/analytic_sleep_by_time.rs"]
mod analytic_sleep_by_time_oracle;
#[cfg(test)]
#[path = "../tests/analytic_sleep_spring_creep.rs"]
mod analytic_sleep_spring_creep_oracle;
