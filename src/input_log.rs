//! What a visitor did to a world, in order and by step, so that it can be done again: from the log and the same first
//! state, a deterministic world comes to the same `state_digest`. A log travels as a short code with the first bytes
//! of the digest it should reach, which is how two places show that they agree.
//!
//! A code of the second form ([`InputLog::to_code_v2`]) also says what it is replayed against: the generation (the
//! world's rules under this build's stepping, [`PhysicsWorld::law_id`] with [`crate::PHYSICS_SEMANTICS_ID`], and the
//! step length), the first state and the number of steps. [`InputLog::replay_checked`] compares them before it runs a
//! step and the digest after the last, and answers with a [`Verdict`]: the same state, a state that diverged (the
//! inputs, or the log is not this world's), another generation, or another first state. A code of the first form
//! carries only the digest head; [`InputLog::replay_v1_checked`] answers the same state or [`Verdict::V1CannotTell`].
//!
//! The heads are 4 bytes: two places that disagree show the same head by accident with probability `2^-32` per pair,
//! and a generation that collides by accident reads as [`Verdict::Diverged`] after the replay. They show agreement;
//! they are not a check against a code made to deceive.

#[cfg(not(feature = "std"))]
use alloc::string::{String, ToString};
#[cfg(not(feature = "std"))]
use alloc::vec::Vec;

use crate::math::Fix128;
use crate::solver::PhysicsWorld;
use crate::touch::Touch;
use sha2::{Digest, Sha256};

/// The largest byte form of a touch log [`InputLog::from_bytes_bounded`] reads (1 MiB)
pub const TOUCH_LOG_MAX_BYTES: usize = 1 << 20;

/// An input that can be written into a log
pub trait LogInput: Sized {
    /// Append this input's bytes
    fn write(&self, out: &mut Vec<u8>);
    /// Read one input from the front of `bytes`, moving past it. `None` when they are not one
    fn read(bytes: &mut &[u8]) -> Option<Self>;
}

/// Bytes as an input, for a host that writes its own: their length, then them
impl LogInput for Vec<u8> {
    fn write(&self, out: &mut Vec<u8>) {
        let mut n = self.len();
        while n >= 0x80 {
            out.push((n as u8 & 0x7f) | 0x80);
            n >>= 7;
        }
        out.push(n as u8);
        out.extend_from_slice(self);
    }

    fn read(bytes: &mut &[u8]) -> Option<Self> {
        let mut n = 0usize;
        let mut shift = 0u32;
        loop {
            let (&b, after) = bytes.split_first()?;
            *bytes = after;
            if shift >= usize::MAX.count_ones() {
                return None;
            }
            n |= usize::from(b & 0x7f).checked_shl(shift)?;
            shift += 7;
            if b & 0x80 == 0 {
                break;
            }
        }
        if n > bytes.len() {
            return None;
        }
        let (mine, after) = bytes.split_at(n);
        *bytes = after;
        Some(mine.to_vec())
    }
}

/// Why a log or a code was refused
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LogError {
    /// A step before the last one recorded
    Backwards,
    /// The text is not a code
    NotACode,
}

/// Why the byte form of a touch log was refused
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LogDecodeError {
    /// The bytes end before the log does
    Truncated,
    /// Bytes are left after the log
    Trailing,
    /// A step at or after the bound
    StepOutOfRange,
    /// A grab of a body at or after the bound
    BodyOutOfRange,
    /// A step or a count that does not fit in 64 bits
    Overflow,
    /// More bytes than [`TOUCH_LOG_MAX_BYTES`]
    TooLarge,
    /// Bytes that are not a touch, or not in the one form [`InputLog::to_bytes`] writes
    Malformed,
}

/// The tag the replay generation hash begins with ([`ReplayHeader::generation_of`])
pub const REPLAY_GENERATION_DOMAIN: &[u8] = b"alice-physics/replay/v2";

/// What a second-form code is replayed against and where it should arrive
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ReplayHeader {
    /// The first 4 bytes of [`ReplayHeader::generation_of`] the first state and the step length
    pub generation: [u8; 4],
    /// The first 4 bytes of the first state's `state_digest`
    pub first: [u8; 4],
    /// How many steps the replay runs
    pub steps: u64,
    /// The first 4 bytes of the `state_digest` after the last step
    pub reached: [u8; 4],
}

impl ReplayHeader {
    /// The first 4 bytes of SHA-256 over [`REPLAY_GENERATION_DOMAIN`], the world's
    /// `law_id(&PHYSICS_SEMANTICS_ID)` and `dt` (its raw high and low words, big-endian): a different build's
    /// stepping, different rules or a different step length give another generation
    #[must_use]
    pub fn generation_of(world: &PhysicsWorld, dt: Fix128) -> [u8; 4] {
        let mut h = Sha256::new();
        h.update(REPLAY_GENERATION_DOMAIN);
        h.update(world.law_id(&crate::PHYSICS_SEMANTICS_ID));
        h.update(dt.hi.to_be_bytes());
        h.update(dt.lo.to_be_bytes());
        let d = h.finalize();
        [d[0], d[1], d[2], d[3]]
    }

    /// The header of a run that started from `start` (read before its first step), ran `steps` steps of `dt` and
    /// reached the digest `reached`
    #[must_use]
    pub fn of(start: &PhysicsWorld, dt: Fix128, steps: u64, reached: &[u8; 32]) -> Self {
        let first = start.state_digest();
        Self {
            generation: Self::generation_of(start, dt),
            first: [first[0], first[1], first[2], first[3]],
            steps,
            reached: [reached[0], reached[1], reached[2], reached[3]],
        }
    }
}

/// What a code holds besides its log
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Coded {
    /// A first-form code: only the head of the digest it reached (the step count travels outside it)
    V1 {
        /// The first 4 bytes of the digest after the last step
        reached: [u8; 4],
    },
    /// A second-form code
    V2(ReplayHeader),
}

/// What a checked replay found
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Verdict {
    /// The replay reached the digest the code carries
    Same,
    /// Same generation and first state, another digest after the replay: the inputs differ, or the log is not this
    /// world's
    Diverged,
    /// The code was made under other rules, another build's stepping or another step length; no step was run
    OtherGeneration,
    /// Same generation, another first state; no step was run
    FirstStateDiffers,
    /// A first-form code whose head the replay did not reach: it carries no generation or first state, so it cannot
    /// tell a changed input from a changed world
    V1CannotTell,
}

/// The most a checked replay may run
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ReplayBudget {
    /// Steps at most
    pub max_steps: u64,
}

/// Why a replay did not run to the end
#[derive(Clone, Debug, PartialEq)]
pub enum ReplayError {
    /// The code asks for more steps than the budget allows; nothing was run
    OverBudget {
        /// The steps the code asks for
        steps: u64,
        /// The budget
        max: u64,
    },
    /// Step `step` (counted from 0) did not run normally. When `error` is a refusal made before the step
    /// ([`crate::world_participant::StepError::wrote_world`] is `false`) the world is as steps `0..step` left it, the
    /// inputs of step `step` not yet given. When it is `true` (a fault arose during step `step`) the world holds that
    /// step's result and is faulted
    Step {
        /// The step that did not run normally
        step: u64,
        /// What the world's step returned
        error: crate::world_participant::StepError,
    },
}

fn head4(d: &[u8; 32]) -> [u8; 4] {
    [d[0], d[1], d[2], d[3]]
}

fn write_hex4(out: &mut String, b4: &[u8; 4]) {
    for b in b4 {
        out.push(char::from(HEX[usize::from(b >> 4)]));
        out.push(char::from(HEX[usize::from(b & 15)]));
    }
}

fn read_hex4(text: &str) -> Result<[u8; 4], LogError> {
    let t = text.as_bytes();
    if t.len() != 8 {
        return Err(LogError::NotACode);
    }
    let mut out = [0u8; 4];
    for (k, d) in out.iter_mut().enumerate() {
        *d = (hex_value(t[k * 2]).ok_or(LogError::NotACode)? << 4)
            | hex_value(t[k * 2 + 1]).ok_or(LogError::NotACode)?;
    }
    Ok(out)
}

/// A step count in the one decimal spelling [`InputLog::to_code_v2`] writes: digits only, no leading zero
fn read_steps(text: &str) -> Result<u64, LogError> {
    let t = text.as_bytes();
    if t.is_empty() || !t.iter().all(u8::is_ascii_digit) || (t.len() > 1 && t[0] == b'0') {
        return Err(LogError::NotACode);
    }
    text.parse().map_err(|_| LogError::NotACode)
}

fn write_varint(mut n: u64, out: &mut Vec<u8>) {
    while n >= 0x80 {
        out.push(n.to_le_bytes()[0] | 0x80);
        n >>= 7;
    }
    out.push(n.to_le_bytes()[0]);
}

/// A LEB128 number from the front of `bytes`: `Truncated` when they end inside it, `Overflow` past 64 bits
fn read_varint(bytes: &mut &[u8]) -> Result<u64, LogDecodeError> {
    let mut n = 0u64;
    let mut shift = 0u32;
    loop {
        let (&b, after) = bytes.split_first().ok_or(LogDecodeError::Truncated)?;
        *bytes = after;
        if shift > 63 || (shift == 63 && b & 0x7e != 0) {
            return Err(LogDecodeError::Overflow);
        }
        n |= u64::from(b & 0x7f) << shift;
        shift += 7;
        if b & 0x80 == 0 {
            return Ok(n);
        }
    }
}

/// Steps and inputs, in order
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct InputLog<I> {
    entries: Vec<(u64, I)>,
}

impl<I> Default for InputLog<I> {
    fn default() -> Self {
        Self {
            entries: Vec::new(),
        }
    }
}

impl<I: LogInput> InputLog<I> {
    /// An empty log
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// What happened at `step`
    pub fn record(&mut self, step: u64, input: I) -> Result<(), LogError> {
        if self.entries.last().is_some_and(|(last, _)| step < *last) {
            return Err(LogError::Backwards);
        }
        self.entries.push((step, input));
        Ok(())
    }

    /// The entries, in order
    #[must_use]
    pub fn entries(&self) -> &[(u64, I)] {
        &self.entries
    }

    /// Run `steps` steps of `dt`, giving `apply` each input before the step it was recorded at. An input recorded at
    /// or after `steps` is given after the last step
    ///
    /// Before giving a step's inputs, the step is checked
    /// ([`PhysicsWorld::check_step_refusal`]): a refusal stops the replay there with the world as the earlier steps
    /// left it. `apply` is the caller's code, so a refusal its own writes cause is found by the step itself, after
    /// those writes: undoing what `apply` did is then the caller's (restore a snapshot)
    ///
    /// # Errors
    ///
    /// [`ReplayError::Step`] with the step and the world's [`crate::world_participant::StepError`]; its
    /// [`crate::world_participant::StepError::wrote_world`] says whether that step wrote the world. The inputs after
    /// it are not given
    pub fn replay(
        &self,
        world: &mut PhysicsWorld,
        steps: u64,
        dt: Fix128,
        mut apply: impl FnMut(&mut PhysicsWorld, &I),
    ) -> Result<(), ReplayError> {
        let mut next = 0;
        for step in 0..steps {
            world
                .check_step_refusal(dt)
                .map_err(|error| ReplayError::Step { step, error })?;
            while next < self.entries.len() && self.entries[next].0 <= step {
                apply(world, &self.entries[next].1);
                next += 1;
            }
            world
                .step(dt)
                .map_err(|error| ReplayError::Step { step, error })?;
        }
        for (_, input) in &self.entries[next..] {
            apply(world, input);
        }
        Ok(())
    }

    /// The log as bytes: `[count varint][(step delta varint, input)…]`, the deltas from the step before (the first
    /// from 0)
    #[must_use]
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::new();
        write_varint(self.entries.len() as u64, &mut out);
        let mut last = 0u64;
        for (step, input) in &self.entries {
            write_varint(step - last, &mut out);
            last = *step;
            input.write(&mut out);
        }
        out
    }

    /// The log as a code that survives a link: the digest's first four bytes, then the inputs (the first form; the
    /// second, [`Self::to_code_v2`], also carries the generation, the first state and the step count)
    #[must_use]
    pub fn to_code(&self, digest: &[u8; 32]) -> String {
        let mut out = String::new();
        write_hex4(&mut out, &head4(digest));
        out.push('-');
        self.write_body(&mut out);
        out
    }

    /// The log as a second-form code: `v2.<generation>.<first>.<steps>.<reached>-<inputs>`, the three heads as 8
    /// lower-case hex digits, the steps in decimal
    #[must_use]
    pub fn to_code_v2(&self, header: &ReplayHeader) -> String {
        let mut out = String::from("v2.");
        write_hex4(&mut out, &header.generation);
        out.push('.');
        write_hex4(&mut out, &header.first);
        out.push('.');
        out.push_str(&header.steps.to_string());
        out.push('.');
        write_hex4(&mut out, &header.reached);
        out.push('-');
        self.write_body(&mut out);
        out
    }

    fn write_body(&self, out: &mut String) {
        let mut bytes = Vec::new();
        let mut last = 0u64;
        for (step, input) in &self.entries {
            let mut gap = step - last;
            last = *step;
            while gap >= 0x80 {
                bytes.push((gap as u8 & 0x7f) | 0x80);
                gap >>= 7;
            }
            bytes.push(gap as u8);
            input.write(&mut bytes);
        }
        out.reserve(bytes.len() * 4 / 3 + 4);
        for chunk in bytes.chunks(3) {
            let n =
                chunk.iter().fold(0u32, |n, b| (n << 8) | u32::from(*b)) << (8 * (3 - chunk.len()));
            for k in 0..=chunk.len() {
                out.push(char::from(LETTERS[((n >> (18 - 6 * k)) & 63) as usize]));
            }
        }
    }

    /// A first-form code back into the digest's first bytes and the log
    pub fn from_code(code: &str) -> Result<([u8; 4], Self), LogError> {
        let (head, tail) = code.split_once('-').ok_or(LogError::NotACode)?;
        Ok((read_hex4(head)?, Self::read_body(tail)?))
    }

    /// A code of either form back into what it holds and the log
    pub fn from_code_any(code: &str) -> Result<(Coded, Self), LogError> {
        let Some(rest) = code.strip_prefix("v2.") else {
            let (reached, log) = Self::from_code(code)?;
            return Ok((Coded::V1 { reached }, log));
        };
        let (head, tail) = rest.split_once('-').ok_or(LogError::NotACode)?;
        let mut parts = head.split('.');
        let mut next = || parts.next().ok_or(LogError::NotACode);
        let generation = read_hex4(next()?)?;
        let first = read_hex4(next()?)?;
        let steps = read_steps(next()?)?;
        let reached = read_hex4(next()?)?;
        if parts.next().is_some() {
            return Err(LogError::NotACode);
        }
        let header = ReplayHeader {
            generation,
            first,
            steps,
            reached,
        };
        Ok((Coded::V2(header), Self::read_body(tail)?))
    }

    fn read_body(tail: &str) -> Result<Self, LogError> {
        let mut bytes = Vec::with_capacity(tail.len() * 3 / 4);
        for chunk in tail.as_bytes().chunks(4) {
            // one letter alone cannot end a code: it would hold less than a byte
            if chunk.len() == 1 {
                return Err(LogError::NotACode);
            }
            let mut n = 0u32;
            for (k, c) in chunk.iter().enumerate() {
                n |= letter_value(*c).ok_or(LogError::NotACode)? << (18 - 6 * k);
            }
            for k in 0..chunk.len() - 1 {
                bytes.push((n >> (16 - 8 * k)) as u8);
            }
        }
        let mut rest = bytes.as_slice();
        let mut log = Self::new();
        let mut step = 0u64;
        while !rest.is_empty() {
            let mut gap = 0u64;
            let mut shift = 0u32;
            loop {
                let (&b, after) = rest.split_first().ok_or(LogError::NotACode)?;
                rest = after;
                if shift >= 64 || (shift == 63 && b & 0x7e != 0) {
                    return Err(LogError::NotACode);
                }
                gap |= u64::from(b & 0x7f) << shift;
                shift += 7;
                if b & 0x80 == 0 {
                    break;
                }
            }
            step = step.checked_add(gap).ok_or(LogError::NotACode)?;
            let input = I::read(&mut rest).ok_or(LogError::NotACode)?;
            log.entries.push((step, input));
        }
        Ok(log)
    }

    /// Replay against a second-form header and say what it found. Refuses a header past `budget` before anything.
    /// Checks the generation of (`world`, `dt`), then the first state's digest, before the first step: a mismatch
    /// answers [`Verdict::OtherGeneration`] or [`Verdict::FirstStateDiffers`] and leaves `world` as it was. Otherwise
    /// runs [`Self::replay`] for `header.steps` steps and compares the digest it reached.
    ///
    /// # Errors
    ///
    /// [`ReplayError::OverBudget`] when `header.steps > budget.max_steps`; [`ReplayError::Step`] when a step of the
    /// replay did not run normally (see [`Self::replay`]).
    pub fn replay_checked(
        &self,
        world: &mut PhysicsWorld,
        header: &ReplayHeader,
        dt: Fix128,
        budget: ReplayBudget,
        apply: impl FnMut(&mut PhysicsWorld, &I),
    ) -> Result<Verdict, ReplayError> {
        if header.steps > budget.max_steps {
            return Err(ReplayError::OverBudget {
                steps: header.steps,
                max: budget.max_steps,
            });
        }
        if ReplayHeader::generation_of(world, dt) != header.generation {
            return Ok(Verdict::OtherGeneration);
        }
        if head4(&world.state_digest()) != header.first {
            return Ok(Verdict::FirstStateDiffers);
        }
        self.replay(world, header.steps, dt, apply)?;
        Ok(if head4(&world.state_digest()) == header.reached {
            Verdict::Same
        } else {
            Verdict::Diverged
        })
    }

    /// Replay a first-form code (its step count from the caller) and say what it found: [`Verdict::Same`] when the
    /// head is reached, otherwise [`Verdict::V1CannotTell`] (the code holds no generation or first state to say why).
    ///
    /// # Errors
    ///
    /// [`ReplayError::OverBudget`] when `steps > budget.max_steps`; nothing is run. [`ReplayError::Step`] when a
    /// step of the replay did not run normally (see [`Self::replay`]).
    pub fn replay_v1_checked(
        &self,
        world: &mut PhysicsWorld,
        steps: u64,
        reached: [u8; 4],
        dt: Fix128,
        budget: ReplayBudget,
        apply: impl FnMut(&mut PhysicsWorld, &I),
    ) -> Result<Verdict, ReplayError> {
        if steps > budget.max_steps {
            return Err(ReplayError::OverBudget {
                steps,
                max: budget.max_steps,
            });
        }
        self.replay(world, steps, dt, apply)?;
        Ok(if head4(&world.state_digest()) == reached {
            Verdict::Same
        } else {
            Verdict::V1CannotTell
        })
    }
}

const HEX: &[u8; 16] = b"0123456789abcdef";
const LETTERS: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_";

fn hex_value(c: u8) -> Option<u8> {
    match c {
        b'0'..=b'9' => Some(c - b'0'),
        b'a'..=b'f' => Some(c - b'a' + 10),
        _ => None,
    }
}

fn letter_value(c: u8) -> Option<u32> {
    match c {
        b'A'..=b'Z' => Some(u32::from(c - b'A')),
        b'a'..=b'z' => Some(u32::from(c - b'a') + 26),
        b'0'..=b'9' => Some(u32::from(c - b'0') + 52),
        b'-' => Some(62),
        b'_' => Some(63),
        _ => None,
    }
}

impl InputLog<Touch> {
    /// A touch log from the bytes [`Self::to_bytes`] writes, read only in that exact form: every step below
    /// `max_step`, every grab of a body below `max_body`, no bytes left over, at most [`TOUCH_LOG_MAX_BYTES`].
    ///
    /// # Errors
    ///
    /// The [`LogDecodeError`] that applies (the first one met, reading from the front).
    pub fn from_bytes_bounded(
        bytes: &[u8],
        max_step: u64,
        max_body: u32,
    ) -> Result<Self, LogDecodeError> {
        if bytes.len() > TOUCH_LOG_MAX_BYTES {
            return Err(LogDecodeError::TooLarge);
        }
        let mut rest = bytes;
        let count = read_varint(&mut rest)?;
        // every entry takes at least two bytes (a delta and a tag), so a larger count is cut short
        if count > (rest.len() / 2) as u64 {
            return Err(LogDecodeError::Truncated);
        }
        let mut log = Self::new();
        let mut step = 0u64;
        for _ in 0..count {
            let delta = read_varint(&mut rest)?;
            step = step.checked_add(delta).ok_or(LogDecodeError::Overflow)?;
            if step >= max_step {
                return Err(LogDecodeError::StepOutOfRange);
            }
            if rest.is_empty() {
                return Err(LogDecodeError::Truncated);
            }
            let touch = Touch::read(&mut rest).ok_or(LogDecodeError::Malformed)?;
            if let Touch::Grab { body, .. } = touch {
                if body >= max_body {
                    return Err(LogDecodeError::BodyOutOfRange);
                }
            }
            log.entries.push((step, touch));
        }
        if !rest.is_empty() {
            return Err(LogDecodeError::Trailing);
        }
        // one form only: a longer spelling of the same numbers (a padded varint) reads as the same log
        if log.to_bytes() != bytes {
            return Err(LogDecodeError::Malformed);
        }
        Ok(log)
    }
}
