//! Deterministic Netcode Foundation
//!
//! Frame-based deterministic simulation wrapper for lockstep/rollback netcode.
//!
//! # Core Principle
//!
//! ```text
//! Same Inputs + Same Initial State → Bit-Exact Same Output (on all clients)
//! ```
//!
//! Because ALICE-Physics uses 128-bit fixed-point arithmetic with fixed iteration
//! counts, the simulation is fully deterministic. This means:
//!
//! - **No state synchronization needed** — only sync player inputs
//! - **Bandwidth**: 102 bytes/player/frame ([`FrameInput::to_wire`]) instead of ~160 bytes/body/frame
//! - **Rollback**: Save/restore snapshots for client-side prediction
//! - **Desync detection**: Compare state checksums across clients
//!
//! # Usage
//!
//! ```
//! use alice_physics_core::netcode::{DeterministicSimulation, FrameInput, NetcodeConfig};
//! use alice_physics_core::Vec3Fix;
//!
//! // Both clients create identical simulation
//! let mut sim = DeterministicSimulation::new(NetcodeConfig::default());
//!
//! // Each frame: collect inputs from all players, advance simulation
//! let inputs = vec![
//!     FrameInput::new(0).with_movement(Vec3Fix::from_int(1, 0, 0)),
//!     FrameInput::new(1).with_movement(Vec3Fix::from_int(0, 0, -1)),
//! ];
//!
//! let checksum = sim.advance_frame(&inputs).expect("nothing in this world is refused");
//! // checksum is identical on all clients if inputs match
//! ```
//!
//! # Bandwidth Model
//!
//! | Approach | Per-Frame Bandwidth (10 bodies) |
//! |----------|-------------------------------|
//! | State sync (traditional) | ~1,600 bytes (160B × 10) |
//! | **Input sync (ALICE)** | **~40 bytes (20B × 2 players)** |
//! | Savings | **97.5%** |

use crate::math::{Fix128, Vec3Fix};
use crate::solver::{PhysicsConfig, PhysicsWorld, RigidBody};
use crate::world_participant::StepError;

#[cfg(not(feature = "std"))]
use alloc::{collections::VecDeque, vec, vec::Vec};
#[cfg(feature = "std")]
use std::collections::VecDeque;

// ============================================================================
// Frame Input
// ============================================================================

/// Player input for a single simulation frame.
///
/// Compact, deterministic representation of all player actions.
/// Wire size: [`FrameInput::WIRE_BYTES`] = 102 bytes, every bit of every field
/// ([`FrameInput::to_wire`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FrameInput {
    /// Player identifier (0-based)
    pub player_id: u8,
    /// Movement direction (fixed-point, normalized by game logic)
    pub movement: Vec3Fix,
    /// Action bitfield (jump=0x1, fire=0x2, interact=0x4, etc.)
    pub actions: u32,
    /// Aim direction (yaw/pitch encoded as fixed-point)
    pub aim_direction: Vec3Fix,
}

impl FrameInput {
    /// Create a new empty input for the given player
    #[inline]
    #[must_use]
    pub const fn new(player_id: u8) -> Self {
        Self {
            player_id,
            movement: Vec3Fix::ZERO,
            actions: 0,
            aim_direction: Vec3Fix::ZERO,
        }
    }

    /// Set movement direction
    #[inline]
    #[must_use]
    pub const fn with_movement(mut self, movement: Vec3Fix) -> Self {
        self.movement = movement;
        self
    }

    /// Set action bitfield
    #[inline]
    #[must_use]
    pub const fn with_actions(mut self, actions: u32) -> Self {
        self.actions = actions;
        self
    }

    /// Set aim direction
    #[inline]
    #[must_use]
    pub const fn with_aim(mut self, aim: Vec3Fix) -> Self {
        self.aim_direction = aim;
        self
    }

    /// Check if a specific action bit is set
    #[inline]
    #[must_use]
    pub const fn has_action(&self, bit: u32) -> bool {
        self.actions & bit != 0
    }

    /// Version byte of [`Self::to_wire`].
    pub const WIRE_VERSION: u8 = 1;

    /// Length of [`Self::to_wire`]: version, player id, movement and aim as
    /// three `Fix128` each (`hi` then `lo`, little-endian), actions.
    pub const WIRE_BYTES: usize = 102;

    /// Length of the pre-4.0.0 form, which kept only the integer part of
    /// movement and aim; [`Self::from_wire`] refuses it.
    pub const LEGACY_BYTES: usize = 20;

    /// Encode every bit of the input (little-endian):
    ///
    /// | bytes | content |
    /// |---|---|
    /// | 0 | [`Self::WIRE_VERSION`] |
    /// | 1 | `player_id` |
    /// | 2..50 | `movement` x, y, z: `hi: i64`, `lo: u64` each |
    /// | 50..54 | `actions: u32` |
    /// | 54..102 | `aim_direction` x, y, z: `hi: i64`, `lo: u64` each |
    ///
    /// [`Self::from_wire`] of the result is `self`, so a peer that applies
    /// its own input and sends this form stays in step with the peers that
    /// decode it.
    #[must_use]
    pub fn to_wire(&self) -> [u8; Self::WIRE_BYTES] {
        fn put(buf: &mut [u8], at: &mut usize, bytes: &[u8]) {
            buf[*at..*at + bytes.len()].copy_from_slice(bytes);
            *at += bytes.len();
        }
        let mut buf = [0u8; Self::WIRE_BYTES];
        let mut at = 0;
        put(&mut buf, &mut at, &[Self::WIRE_VERSION, self.player_id]);
        for v in [self.movement.x, self.movement.y, self.movement.z] {
            put(&mut buf, &mut at, &v.hi.to_le_bytes());
            put(&mut buf, &mut at, &v.lo.to_le_bytes());
        }
        put(&mut buf, &mut at, &self.actions.to_le_bytes());
        for v in [
            self.aim_direction.x,
            self.aim_direction.y,
            self.aim_direction.z,
        ] {
            put(&mut buf, &mut at, &v.hi.to_le_bytes());
            put(&mut buf, &mut at, &v.lo.to_le_bytes());
        }
        debug_assert_eq!(at, Self::WIRE_BYTES);
        buf
    }

    /// Decode [`Self::to_wire`].
    ///
    /// # Errors
    ///
    /// [`WireError::Legacy`] for a [`Self::LEGACY_BYTES`]-byte input (the
    /// pre-4.0.0 form, which lost the fraction: it is not read as a value);
    /// [`WireError::Length`] for any other length than [`Self::WIRE_BYTES`];
    /// [`WireError::Version`] when the version byte is not
    /// [`Self::WIRE_VERSION`].
    pub fn from_wire(data: &[u8]) -> Result<Self, WireError> {
        if data.len() == Self::LEGACY_BYTES {
            return Err(WireError::Legacy);
        }
        if data.len() != Self::WIRE_BYTES {
            return Err(WireError::Length { found: data.len() });
        }
        if data[0] != Self::WIRE_VERSION {
            return Err(WireError::Version { found: data[0] });
        }
        let word = |at: usize| {
            let mut b = [0u8; 8];
            b.copy_from_slice(&data[at..at + 8]);
            b
        };
        let fix = |at: usize| {
            Fix128::from_raw(
                i64::from_le_bytes(word(at)),
                u64::from_le_bytes(word(at + 8)),
            )
        };
        let vec = |at: usize| Vec3Fix::new(fix(at), fix(at + 16), fix(at + 32));
        let mut actions = [0u8; 4];
        actions.copy_from_slice(&data[50..54]);
        Ok(Self {
            player_id: data[1],
            movement: vec(2),
            actions: u32::from_le_bytes(actions),
            aim_direction: vec(54),
        })
    }
}

/// Why [`FrameInput::from_wire`] refused its input.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum WireError {
    /// The pre-4.0.0 20-byte form, which kept only the integer part of
    /// movement and aim.
    Legacy,
    /// Neither [`FrameInput::WIRE_BYTES`] nor [`FrameInput::LEGACY_BYTES`] long.
    Length {
        /// The length given.
        found: usize,
    },
    /// The version byte is not [`FrameInput::WIRE_VERSION`].
    Version {
        /// The version byte given.
        found: u8,
    },
}

impl core::fmt::Display for WireError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Legacy => write!(
                f,
                "a 20-byte frame input (the form before 4.0.0, without the fraction) is not read"
            ),
            Self::Length { found } => write!(
                f,
                "a frame input is {} bytes, not {found}",
                FrameInput::WIRE_BYTES
            ),
            Self::Version { found } => write!(
                f,
                "frame input wire version {found}, this build reads {}",
                FrameInput::WIRE_VERSION
            ),
        }
    }
}

// ============================================================================
// Simulation Checksum
// ============================================================================

/// XOR rolling checksum of the entire physics state.
///
/// Computed from position + velocity + rotation of all bodies.
/// Two simulations with identical inputs will produce identical checksums.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SimulationChecksum(pub u64);

impl SimulationChecksum {
    /// Compute checksum from current world state.
    ///
    /// Uses XOR-rotate mixing per body for O(n) computation.
    /// Avalanche mixing ensures single-bit differences propagate.
    /// # 被覆は `serialize_state` の blob に従う (単一源化、B-13)
    ///
    /// 旧実装は field を手で並べており、**position は `.hi` + `.lo`、velocity と
    /// rotation は `.hi` だけ、`angular_velocity` は 1 語も**混ぜていなかった
    /// 208 byte/body のうち **角速度 48 byte + 小数語 56 byte が盲点**で、
    /// 「角速度が完全に別の 2 世界」「velocity.y が 1 ulp 違う 2 世界」が
    /// いずれも同一 checksum になる = **desync 検出が false green になりうる**
    /// (`tests/wm08_checksum_coverage.rs` が red を実測してから置換した)
    ///
    /// 検証の道具が状態の被覆より狭いのが原因なので、**blob の全 byte から
    /// 導出**して被覆の定義を 1 箇所にした ⇒ 以後 `serialize_state` に state を
    /// 足すと checksum も自動で追従する (盲点が構造的に生まれない)
    ///
    /// ⚠️ **checksum の値は旧実装と変わる** 同一 version 同士の比較にのみ使う
    /// こと (lockstep の peer 間で version を混ぜない)
    #[must_use]
    pub fn from_world(world: &PhysicsWorld) -> Self {
        let blob = world.serialize_state();
        let mut hash: u64 = 0;
        for (i, chunk) in blob.chunks(8).enumerate() {
            let mut word = [0u8; 8];
            word[..chunk.len()].copy_from_slice(chunk);
            // index を混ぜる — 混ぜないと 2 つの word の入れ替えが XOR で消える
            let mut h = u64::from_le_bytes(word) ^ (i as u64).rotate_left(32);
            // Avalanche (WyHash-style、旧実装と同じ混合)
            h = (h ^ (h >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
            h = (h ^ (h >> 27)).wrapping_mul(0x94d049bb133111eb);
            h ^= h >> 31;
            hash ^= h;
        }
        Self(hash)
    }
}

// ============================================================================
// Simulation Snapshot (for Rollback)
// ============================================================================

/// Complete physics state snapshot for rollback.
///
/// Captures the full deterministic state at a given frame so the simulation
/// can be rewound and replayed with corrected inputs.
#[derive(Clone, Debug)]
pub struct SimulationSnapshot {
    /// Frame number this snapshot was taken at
    pub frame: u64,
    /// Serialized physics world state
    pub state: Vec<u8>,
    /// Checksum at this frame
    pub checksum: SimulationChecksum,
}

// ============================================================================
// Netcode Configuration
// ============================================================================

/// Configuration for deterministic netcode simulation
#[derive(Clone, Debug)]
pub struct NetcodeConfig {
    /// Physics solver configuration
    pub physics: PhysicsConfig,
    /// Fixed timestep (default: 1/60 second)
    pub fixed_dt: Fix128,
    /// Maximum snapshots to keep for rollback (default: 10)
    pub max_snapshots: usize,
    /// Checksum history length (default: 120 frames = 2 seconds)
    pub checksum_history_len: usize,
    /// Number of players
    pub player_count: u8,
}

impl Default for NetcodeConfig {
    fn default() -> Self {
        Self {
            physics: PhysicsConfig::default(),
            fixed_dt: Fix128::from_ratio(1, 60),
            max_snapshots: 10,
            checksum_history_len: 120,
            player_count: 2,
        }
    }
}

// ============================================================================
// Input Applicator (game-specific force mapping)
// ============================================================================

/// Trait for mapping player inputs to physics forces/impulses.
///
/// Implement this to define how your game's inputs affect physics bodies.
///
/// ```rust,ignore
/// struct MyInputApplicator;
///
/// impl InputApplicator for MyInputApplicator {
///     fn apply(&self, world: &mut PhysicsWorld, player_id: u8,
///              body_index: usize, input: &FrameInput, dt: Fix128) {
///         let body = &mut world.bodies[body_index];
///         // Apply movement as velocity
///         body.velocity.x = body.velocity.x + input.movement.x * dt;
///         body.velocity.z = body.velocity.z + input.movement.z * dt;
///         // Jump
///         if input.has_action(0x1) {
///             body.velocity.y = Fix128::from_int(5);
///         }
///     }
/// }
/// ```
pub trait InputApplicator {
    /// Apply a player's input to their controlled body.
    fn apply(
        &self,
        world: &mut PhysicsWorld,
        player_id: u8,
        body_index: usize,
        input: &FrameInput,
        dt: Fix128,
    );
}

/// Default input applicator: movement → velocity, action bit 0 → jump.
pub struct DefaultInputApplicator {
    /// Movement speed multiplier
    pub move_speed: Fix128,
    /// Jump impulse magnitude
    pub jump_impulse: Fix128,
}

impl Default for DefaultInputApplicator {
    fn default() -> Self {
        Self {
            move_speed: Fix128::from_int(5),
            jump_impulse: Fix128::from_int(8),
        }
    }
}

impl InputApplicator for DefaultInputApplicator {
    fn apply(
        &self,
        world: &mut PhysicsWorld,
        _player_id: u8,
        body_index: usize,
        input: &FrameInput,
        _dt: Fix128,
    ) {
        if body_index >= world.bodies.len() {
            return;
        }
        let body = &mut world.bodies[body_index];

        // Movement → velocity (horizontal plane)
        body.velocity.x = input.movement.x * self.move_speed;
        body.velocity.z = input.movement.z * self.move_speed;

        // Jump (action bit 0)
        if input.has_action(0x1) && body.velocity.y.is_zero() {
            body.velocity.y = self.jump_impulse;
        }
    }
}

// ============================================================================
// Deterministic Simulation
// ============================================================================

/// Frame-based deterministic simulation wrapper.
///
/// Wraps `PhysicsWorld` with:
/// - Frame counter
/// - Input application pipeline
/// - State checksum computation
/// - Snapshot save/restore for rollback
///
/// # Determinism Guarantee
///
/// Given identical `NetcodeConfig`, identical `add_body()` calls, and identical
/// `advance_frame()` input sequences, two `DeterministicSimulation` instances
/// will produce bit-exact identical states on any platform.
pub struct DeterministicSimulation {
    /// The underlying physics world
    pub world: PhysicsWorld,
    /// Current frame number
    frame: u64,
    /// Fixed timestep
    dt: Fix128,
    /// Player body index mapping: `player_id` → body index
    player_bodies: Vec<Option<usize>>,
    /// Snapshot ring buffer for rollback
    snapshots: VecDeque<SimulationSnapshot>,
    /// Maximum snapshots to keep
    max_snapshots: usize,
    /// Checksum history: (frame, checksum)
    checksum_history: VecDeque<(u64, SimulationChecksum)>,
    /// Maximum checksum history length
    checksum_history_len: usize,
}

impl DeterministicSimulation {
    /// Create a new deterministic simulation
    #[must_use]
    pub fn new(config: NetcodeConfig) -> Self {
        let world = PhysicsWorld::new(config.physics);
        let player_count = config.player_count as usize;

        Self {
            world,
            frame: 0,
            dt: config.fixed_dt,
            player_bodies: vec![None; player_count],
            snapshots: VecDeque::with_capacity(config.max_snapshots + 1),
            max_snapshots: config.max_snapshots,
            checksum_history: VecDeque::with_capacity(config.checksum_history_len + 1),
            checksum_history_len: config.checksum_history_len,
        }
    }

    /// Add a rigid body to the simulation.
    /// Returns the body index.
    pub fn add_body(&mut self, body: RigidBody) -> usize {
        self.world.add_body(body)
    }

    /// Assign a player to control a specific body.
    pub fn assign_player_body(&mut self, player_id: u8, body_index: usize) {
        let pid = player_id as usize;
        if pid >= self.player_bodies.len() {
            self.player_bodies.resize(pid + 1, None);
        }
        self.player_bodies[pid] = Some(body_index);
    }

    /// Advance one frame with the given player inputs.
    ///
    /// 1. Apply inputs to player-controlled bodies
    /// 2. Step physics
    /// 3. Compute and record checksum
    ///
    /// Returns the checksum for this frame.
    ///
    /// # Errors
    ///
    /// As [`Self::advance_frame_with_applicator`]. The default applicator
    /// writes velocities only, which the step's checks do not read, so a
    /// refusal made before the step leaves the world as it was.
    pub fn advance_frame(
        &mut self,
        inputs: &[FrameInput],
    ) -> Result<SimulationChecksum, StepError> {
        self.advance_frame_with_applicator(inputs, &DefaultInputApplicator::default())
    }

    /// Advance one frame with a custom input applicator.
    ///
    /// The step is checked ([`PhysicsWorld::check_step_refusal`]) before any
    /// input is applied, and the frame counter and the checksum history move
    /// only when the step ran normally.
    ///
    /// # Errors
    ///
    /// The world's [`StepError`]; [`Self::frame`] and the checksum history are
    /// unchanged. [`StepError::wrote_world`] says whether the world was
    /// written: `false` for a refusal made before the step, found before any
    /// input is applied when the refusal stands before the inputs; `true` for
    /// a fault that arose during the step (the world is then faulted and
    /// every later frame is refused, restore a snapshot to go on). The
    /// applicator is the caller's code: a refusal its own writes cause is
    /// found by the step after those writes, and undoing them is the
    /// caller's (restore a snapshot).
    pub fn advance_frame_with_applicator(
        &mut self,
        inputs: &[FrameInput],
        applicator: &dyn InputApplicator,
    ) -> Result<SimulationChecksum, StepError> {
        self.world.check_step_refusal(self.dt)?;

        // 1. Apply player inputs (deterministic order: by player_id)
        for input in inputs {
            let pid = input.player_id as usize;
            if let Some(&Some(body_idx)) = self.player_bodies.get(pid) {
                applicator.apply(&mut self.world, input.player_id, body_idx, input, self.dt);
            }
        }

        // 2. Step physics (fully deterministic)
        self.world.step(self.dt)?;
        self.frame += 1;

        // 3. Compute checksum
        let checksum = SimulationChecksum::from_world(&self.world);

        // 4. Record in history
        self.checksum_history.push_back((self.frame, checksum));
        if self.checksum_history.len() > self.checksum_history_len {
            self.checksum_history.pop_front();
        }

        Ok(checksum)
    }

    /// Save a snapshot of the current state for rollback.
    ///
    /// # Panics
    ///
    /// Panics if the snapshot deque is empty after push (should never happen).
    pub fn save_snapshot(&mut self) -> &SimulationSnapshot {
        let state = self.world.serialize_state();
        let checksum = SimulationChecksum::from_world(&self.world);
        let snapshot = SimulationSnapshot {
            frame: self.frame,
            state,
            checksum,
        };
        self.snapshots.push_back(snapshot);
        if self.snapshots.len() > self.max_snapshots {
            self.snapshots.pop_front();
        }
        self.snapshots
            .back()
            .expect("snapshots should not be empty after push")
    }

    /// Restore state from a snapshot (for rollback).
    ///
    /// Returns `true` if the snapshot was found and loaded. Rotations are
    /// restored as stored ([`PhysicsWorld::deserialize_state`]) and brought to
    /// unit length by the next step.
    pub fn load_snapshot(&mut self, frame: u64) -> bool {
        if let Some(snap) = self.snapshots.iter().find(|s| s.frame == frame) {
            let state = snap.state.clone();
            let snap_frame = snap.frame;
            if self.world.deserialize_state(&state) {
                self.frame = snap_frame;
                // Trim checksum history to rollback point
                while self.checksum_history.back().is_some_and(|c| c.0 > frame) {
                    self.checksum_history.pop_back();
                }
                return true;
            }
        }
        false
    }

    /// Get a snapshot for a specific frame (if available).
    #[must_use]
    pub fn get_snapshot(&self, frame: u64) -> Option<&SimulationSnapshot> {
        self.snapshots.iter().find(|s| s.frame == frame)
    }

    /// Compute the current state checksum.
    #[must_use]
    pub fn checksum(&self) -> SimulationChecksum {
        SimulationChecksum::from_world(&self.world)
    }

    /// Current frame number.
    #[inline]
    #[must_use]
    pub const fn frame(&self) -> u64 {
        self.frame
    }

    /// Get checksum for a specific frame from history.
    #[must_use]
    pub fn checksum_at(&self, frame: u64) -> Option<SimulationChecksum> {
        self.checksum_history
            .iter()
            .find(|&&(f, _)| f == frame)
            .map(|&(_, c)| c)
    }

    /// Verify a remote checksum against local history.
    ///
    /// Returns:
    /// - `None` if the frame is not in local history (too old or future)
    /// - `Some(true)` if checksums match (clients in sync)
    /// - `Some(false)` if checksums differ (DESYNC detected!)
    #[must_use]
    pub fn verify_checksum(&self, frame: u64, remote: SimulationChecksum) -> Option<bool> {
        self.checksum_at(frame).map(|local| local == remote)
    }

    /// Get the fixed timestep.
    #[inline]
    #[must_use]
    pub const fn dt(&self) -> Fix128 {
        self.dt
    }

    /// Number of snapshots currently stored.
    #[inline]
    #[must_use]
    pub fn snapshot_count(&self) -> usize {
        self.snapshots.len()
    }
}

// ============================================================================
// Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    fn make_sim(player_count: u8) -> DeterministicSimulation {
        let config = NetcodeConfig {
            player_count,
            ..Default::default()
        };
        let mut sim = DeterministicSimulation::new(config);

        // Add player bodies
        for i in 0..player_count {
            let body = RigidBody::new_dynamic(Vec3Fix::from_int(i as i64 * 5, 10, 0), Fix128::ONE);
            let idx = sim.add_body(body);
            sim.assign_player_body(i, idx);
        }

        // Add ground
        sim.add_body(RigidBody::new_static(Vec3Fix::ZERO));

        sim
    }

    #[test]
    fn test_deterministic_two_sims() {
        // Two independent simulations with identical inputs → bit-exact match
        let mut sim_a = make_sim(2);
        let mut sim_b = make_sim(2);

        let inputs = [
            FrameInput::new(0).with_movement(Vec3Fix::from_int(1, 0, 0)),
            FrameInput::new(1).with_movement(Vec3Fix::from_int(0, 0, -1)),
        ];

        for _ in 0..60 {
            let cs_a = sim_a
                .advance_frame(&inputs)
                .expect("nothing in this scene is refused");
            let cs_b = sim_b
                .advance_frame(&inputs)
                .expect("nothing in this scene is refused");
            assert_eq!(cs_a, cs_b, "Desync at frame {}", sim_a.frame());
        }

        // Verify body positions are bit-exact
        for i in 0..sim_a.world.bodies.len() {
            let a = &sim_a.world.bodies[i];
            let b = &sim_b.world.bodies[i];
            assert_eq!(a.position.x.hi, b.position.x.hi);
            assert_eq!(a.position.x.lo, b.position.x.lo);
            assert_eq!(a.position.y.hi, b.position.y.hi);
            assert_eq!(a.position.y.lo, b.position.y.lo);
            assert_eq!(a.position.z.hi, b.position.z.hi);
            assert_eq!(a.position.z.lo, b.position.z.lo);
        }
    }

    #[test]
    fn test_snapshot_rollback() {
        let mut sim = make_sim(1);
        let input = [FrameInput::new(0).with_movement(Vec3Fix::from_int(1, 0, 0))];

        // Advance 30 frames
        for _ in 0..30 {
            sim.advance_frame(&input)
                .expect("nothing in this scene is refused");
        }
        sim.save_snapshot();
        let checksum_at_30 = sim.checksum();

        // Advance 30 more frames
        for _ in 0..30 {
            sim.advance_frame(&input)
                .expect("nothing in this scene is refused");
        }
        let pos_at_60 = sim.world.bodies[0].position;

        // Rollback to frame 30
        assert!(sim.load_snapshot(30));
        assert_eq!(sim.frame(), 30);
        assert_eq!(sim.checksum(), checksum_at_30);

        // Replay same inputs → same result
        for _ in 0..30 {
            sim.advance_frame(&input)
                .expect("nothing in this scene is refused");
        }
        let pos_replayed = sim.world.bodies[0].position;

        assert_eq!(pos_at_60.x.hi, pos_replayed.x.hi);
        assert_eq!(pos_at_60.y.hi, pos_replayed.y.hi);
        assert_eq!(pos_at_60.z.hi, pos_replayed.z.hi);
    }

    #[test]
    fn test_checksum_verify() {
        let mut sim = make_sim(1);
        let input = [FrameInput::new(0)];

        sim.advance_frame(&input)
            .expect("nothing in this scene is refused");
        let cs1 = sim.checksum();

        // Matching checksum
        assert_eq!(sim.verify_checksum(1, cs1), Some(true));

        // Mismatching checksum
        assert_eq!(
            sim.verify_checksum(1, SimulationChecksum(0xDEADBEEF)),
            Some(false),
        );

        // Unknown frame
        assert_eq!(sim.verify_checksum(999, cs1), None);
    }

    #[test]
    fn test_frame_input_serialization() {
        let input = FrameInput::new(3)
            .with_movement(Vec3Fix::from_int(1, 0, -1))
            .with_actions(0x05)
            .with_aim(Vec3Fix::from_int(0, 1, 0));

        let bytes = input.to_wire();
        let restored = FrameInput::from_wire(&bytes).unwrap();

        assert_eq!(restored.player_id, 3);
        assert_eq!(restored.actions, 0x05);
        assert_eq!(restored.movement.x.hi, 1);
        assert_eq!(restored.movement.z.hi, -1);
        assert_eq!(restored.aim_direction.y.hi, 1);
    }

    #[test]
    fn test_different_inputs_different_checksums() {
        let mut sim_a = make_sim(1);
        let mut sim_b = make_sim(1);

        // Different inputs → different states
        let input_a = [FrameInput::new(0).with_movement(Vec3Fix::from_int(1, 0, 0))];
        let input_b = [FrameInput::new(0).with_movement(Vec3Fix::from_int(-1, 0, 0))];

        for _ in 0..10 {
            sim_a
                .advance_frame(&input_a)
                .expect("nothing in this scene is refused");
            sim_b
                .advance_frame(&input_b)
                .expect("nothing in this scene is refused");
        }

        assert_ne!(sim_a.checksum(), sim_b.checksum());
    }

    #[test]
    fn test_empty_inputs() {
        let mut sim = make_sim(2);

        // No inputs → simulation still advances (gravity, etc.)
        let cs1 = sim
            .advance_frame(&[])
            .expect("nothing in this scene is refused");
        let cs2 = sim
            .advance_frame(&[])
            .expect("nothing in this scene is refused");

        // Checksums should differ (bodies falling under gravity)
        assert_ne!(cs1, cs2);
    }

    #[test]
    fn test_multiple_snapshots() {
        let mut sim = make_sim(1);
        let input = [FrameInput::new(0)];

        // Save snapshots at frames 10, 20, 30
        for f in 0..30 {
            sim.advance_frame(&input)
                .expect("nothing in this scene is refused");
            if (f + 1) % 10 == 0 {
                sim.save_snapshot();
            }
        }

        assert_eq!(sim.snapshot_count(), 3);
        assert!(sim.get_snapshot(10).is_some());
        assert!(sim.get_snapshot(20).is_some());
        assert!(sim.get_snapshot(30).is_some());
        assert!(sim.get_snapshot(15).is_none());

        // Rollback to frame 20
        assert!(sim.load_snapshot(20));
        assert_eq!(sim.frame(), 20);
    }

    fn fractional_input() -> FrameInput {
        FrameInput::new(7)
            .with_movement(Vec3Fix::new(
                Fix128::from_ratio(1, 3),
                Fix128::from_ratio(-5, 7),
                Fix128::from_raw(-2, 0x8000_0000_0000_0001),
            ))
            .with_actions(0x8000_0005)
            .with_aim(Vec3Fix::new(
                Fix128::from_ratio(2, 9),
                Fix128::from_raw(i64::MIN, u64::MAX),
                Fix128::from_ratio(-1, 11),
            ))
    }

    #[test]
    fn wire_layout_puts_every_word_at_its_offset() {
        let input = fractional_input();
        let wire = input.to_wire();
        assert_eq!(wire.len(), FrameInput::WIRE_BYTES);
        assert_eq!(wire[0], FrameInput::WIRE_VERSION);
        assert_eq!(wire[1], 7);
        let words = |v: Vec3Fix| [v.x, v.y, v.z];
        for (k, v) in words(input.movement).into_iter().enumerate() {
            let at = 2 + 16 * k;
            assert_eq!(wire[at..at + 8], v.hi.to_le_bytes(), "movement {k} hi");
            assert_eq!(wire[at + 8..at + 16], v.lo.to_le_bytes(), "movement {k} lo");
        }
        assert_eq!(wire[50..54], 0x8000_0005u32.to_le_bytes());
        for (k, v) in words(input.aim_direction).into_iter().enumerate() {
            let at = 54 + 16 * k;
            assert_eq!(wire[at..at + 8], v.hi.to_le_bytes(), "aim {k} hi");
            assert_eq!(wire[at + 8..at + 16], v.lo.to_le_bytes(), "aim {k} lo");
        }
    }

    #[test]
    fn wire_round_trip_keeps_the_fraction() {
        let input = fractional_input();
        assert_eq!(FrameInput::from_wire(&input.to_wire()), Ok(input));
    }

    #[test]
    fn from_wire_refuses_every_other_length_and_version() {
        let wire = fractional_input().to_wire();
        assert_eq!(
            FrameInput::from_wire(&wire[..FrameInput::LEGACY_BYTES]),
            Err(WireError::Legacy)
        );
        for len in [0, 1, 19, 21, 101] {
            assert_eq!(
                FrameInput::from_wire(&wire[..len]),
                Err(WireError::Length { found: len })
            );
        }
        let mut long = [0u8; FrameInput::WIRE_BYTES + 1];
        long[..FrameInput::WIRE_BYTES].copy_from_slice(&wire);
        assert_eq!(
            FrameInput::from_wire(&long),
            Err(WireError::Length { found: 103 })
        );
        for version in [0u8, 2, u8::MAX] {
            let mut other = wire;
            other[0] = version;
            assert_eq!(
                FrameInput::from_wire(&other),
                Err(WireError::Version { found: version })
            );
        }
    }

    #[test]
    fn wire_error_text_names_what_was_refused() {
        let legacy = format!("{}", WireError::Legacy);
        assert!(
            legacy.contains("20-byte") && legacy.contains("4.0.0"),
            "{legacy}"
        );
        assert_eq!(
            format!("{}", WireError::Length { found: 37 }),
            "a frame input is 102 bytes, not 37"
        );
        assert_eq!(
            format!("{}", WireError::Version { found: 9 }),
            "frame input wire version 9, this build reads 1"
        );
    }
}
