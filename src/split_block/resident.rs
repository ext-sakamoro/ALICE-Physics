//! A [`SplitBlock`](super::SplitBlock) in a world, with one of the world's balls.
//!
//! The block steps its ball with [`SplitFall::step`] and hands the world the force that brings the
//! body to the place the step found. A ball that hasn't touched yet, or has left, is the world's.
//!
//! What the law claims is told apart from what it only carries on with: a ball under one of the
//! marks of [`SplitOutside`] goes on by the same step with closed books, but where it ends isn't
//! claimed.
//!
//! The ball's spin isn't in the law. The block doesn't read it and gives no turning force, so the
//! world goes on turning the ball as if the block weren't there.
//!
//! # MODEL: the force that brings the body to the place the step found
//!
//! - **方程式 (equations)**: with the body at `p` with speed `v`, the place found `q`, the
//!   substep `h` and gravity `g` as a vector, the force is `m ((q − p) / h − g h − v) / h`. The
//!   world's own substep then ends at `q` with the speed `(q − p) / h`. What others gave the ball
//!   is the difference between the speed it has and the one the last substep left it with, and it
//!   goes into the step as a blow.
//!   Across, the body's speed is the mean over the substep, `(q − p) / h`, and not the step's own at
//!   its end, [`SplitBall::speed_across`]. The energy of a push across is counted from the step's
//!   own speed `v`. Counted from the body's speed `u` it would differ by `m d (v − u)` for a push of
//!   `d`, which is 0 for a ball at rest in the middle. In the eight drops of
//!   `a_push_in_a_world_is_the_push_of_the_step_alone`, `v` and `u` were measured 2.4e-3 m/s apart
//!   at 4 substeps. A steady force across is a push in every substep: 0.5 N for ten frames on the
//!   ball in the usual block, worked out by a separate program, books 2.7 % more than force times
//!   way at 4 substeps and 1.1 % more at 8. Such a ball always carries a mark.
//!   A ball that has just left gets one more force, `m Δv / h`, so that its speed is the step's own.
//!   The step itself is in the MODEL section of `fall`, the arms and the crack in the one of
//!   [`split_block`](super).
//! - **単位 (units)**: metres, kilograms, seconds, newtons.
//! - **保存則 (conservation)**: the sums of [`SplitLedger`] close after every substep, over all the
//!   balls the block had. The block stands still whatever the ball does, so the momentum the
//!   ball gives it is gone from the world.
//! - **適用範囲 (range)**: [`SplitReason`] lists what is refused before any force is given, with
//!   the block left as it was. The step goes on under a mark of [`SplitOutside`], and the end isn't
//!   claimed.
//! - **近似 (approximations)**: the force is rounded, so the body comes to the place found but for
//!   the last figures, and the step goes on from its own place. The ball's spin is left out.
//! - **検証 (validation)**: `tests/analytic_split_resident.rs`, where
//!   `a_drop_in_a_world_is_the_drop_of_the_step_alone` holds the force,
//!   `a_push_in_a_world_is_the_push_of_the_step_alone` the blow and
//!   `nobody_pushes_and_the_push_is_exactly_0` that it is 0 when nobody pushes. The sums are in
//!   `another_gravity_after_the_touch_marks_and_the_books_still_close`, substep by substep, and in
//!   `the_books_close_over_two_balls`, from the first touch to the end; the refusals in
//!   `a_refused_step_changes_nothing_and_names_ball_and_reason`.
//! - **段 (tiers)**: L0 only.

use super::{SplitArms, SplitBall, SplitBlock, SplitBlockConfig, SplitBlockError, SplitFall};
use super::{SplitBend, SplitPlace, LAST};
use crate::math::{Fix128, Vec3Fix};
use crate::math_util::{held, past};
use crate::solver::{free_linear_substep, RigidBody};
use crate::vehicle::Fnv;
use crate::world_participant::{
    ObservationSink, Participant, ParticipantFault, ParticipantKind, StateError, StepRule,
    SubstepCtx,
};

#[cfg(not(feature = "std"))]
use alloc::vec::Vec;

/// Snapshot tag of [`SplitBlockParticipant`]: the ASCII code `SPLT`, big endian.
pub const SPLIT_BLOCK_PARTICIPANT_KIND: ParticipantKind =
    ParticipantKind::new(u32::from_be_bytes(*b"SPLT"));

/// Observed channel: depth of the crack's tip (m).
pub const SPLIT_BLOCK_OBS_TIP: u32 = 0;
/// Observed channel: depth of the ball's centre (m), only while the block holds or meets it.
pub const SPLIT_BLOCK_OBS_DOWN: u32 = 1;

/// The fastest a listed ball may be (m/s).
const MAX_SPEED: Fix128 = Fix128::from_int(1000);
/// The farthest the block may be from 0 on each axis (m).
const MAX_PLACE: Fix128 = Fix128::from_int(1_000_000);
/// The farthest a listed ball may be from the block on each axis (m).
const MAX_AWAY: Fix128 = Fix128::from_int(4_000_000);
/// The part by which decimal numbers may be off where they are handed in: 2⁻⁴⁰.
const SAME: Fix128 = Fix128::from_raw(0, 1 << 24);
/// Substeps a second the law was compared at.
const COMPARED_RATE: i64 = 480;
/// Every [`SplitPlace`], in the order a state writes them.
const PLACES: [SplitPlace; 8] = [
    SplitPlace::Free,
    SplitPlace::In,
    SplitPlace::Held,
    SplitPlace::Jammed,
    SplitPlace::JammedAside,
    SplitPlace::Off,
    SplitPlace::Missed,
    SplitPlace::Through,
];

/// Why the law doesn't claim where a ball ends. The first reason stays.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum SplitOutside {
    /// It came faster than the arms can follow without swinging.
    Fast,
    /// It touched off the middle.
    Aside,
    /// Something other than the block and gravity changed its speed or its place after the first
    /// touch.
    Pushed,
    /// The length of the substep changed while it touched, or in the air with a store from the touch.
    Substep,
    /// The block needs hardly more force to split than the ball weighs.
    Balance,
    /// It touched so near the block's lower end that one substep could pass the end.
    End,
    /// Friction closed in the middle of its way: see [`SplitFall::step`].
    Shut,
    /// Gravity changed after the first touch.
    Gravity,
}

impl SplitOutside {
    const ALL: [Self; 8] = [
        Self::Fast,
        Self::Aside,
        Self::Pushed,
        Self::Substep,
        Self::Balance,
        Self::End,
        Self::Shut,
        Self::Gravity,
    ];

    /// The reason in a word.
    #[must_use]
    pub const fn word(self) -> &'static str {
        match self {
            Self::Fast => "fast",
            Self::Aside => "aside",
            Self::Pushed => "pushed",
            Self::Substep => "substep",
            Self::Balance => "balance",
            Self::End => "end",
            Self::Shut => "shut",
            Self::Gravity => "gravity",
        }
    }
}

/// What a step was refused for. The world is as it was before.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum SplitReason {
    /// A substep over 1/240 s or under 10⁻⁵ s.
    Substep,
    /// The substep is too long for this block: see [`SplitArms::coarse_miss`].
    Coarse,
    /// Gravity doesn't point straight down, or is over 1000 m/s².
    Gravity,
    /// The ball's gravity scale isn't 1.
    Scale,
    /// The body's mass or radius isn't the listed one any more.
    Ball,
    /// A hand let the ball go deeper than [`SplitArms::deepest_by_hand`].
    Deep,
    /// A hand let the ball go in the block, but off the middle.
    Aside,
    /// Something put the ball elsewhere, by more than its radius or into the block.
    Moved,
    /// The ball is faster than 1000 m/s, or over 4000 km away from the block.
    Range,
}

impl SplitReason {
    /// The reason in a word.
    #[must_use]
    pub const fn word(self) -> &'static str {
        match self {
            Self::Substep => "substep",
            Self::Coarse => "coarse",
            Self::Gravity => "gravity",
            Self::Scale => "scale",
            Self::Ball => "ball",
            Self::Deep => "deep",
            Self::Aside => "aside",
            Self::Moved => "moved",
            Self::Range => "range",
        }
    }
}

impl core::fmt::Display for SplitReason {
    /// What for, and what helps.
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str(match self {
            Self::Substep => "a substep is at most 1/240 s: take more substeps a frame",
            Self::Coarse => "steps too coarse for this block: take more substeps a frame",
            Self::Gravity => "gravity has to point straight down, up to 1000 m/s^2",
            Self::Scale => "the gravity scale of a listed ball has to be 1",
            Self::Ball => "the mass or the radius of a listed ball changed: list it anew",
            Self::Deep => "a hand can't let the ball go so deep: the block would fall apart at once",
            Self::Aside => "a hand lets the ball go in the middle of the slit",
            Self::Moved => "something moved a listed ball: put it back, or take it off the list",
            Self::Range => "a listed ball is faster than 1000 m/s or over 4000 km away: slow it down or bring it back, or take it off the list",
        })
    }
}

/// Why the last step was refused, and for which ball.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SplitRefusal {
    /// What for.
    pub reason: SplitReason,
    /// The stable id of the ball ([`crate::PhysicsWorld::body_stable_id`]).
    pub ball: u64,
}

/// Where the energy went (J), all balls of this block together.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SplitLedger {
    /// Into splitting.
    pub split: Fix128,
    /// Into rubbing.
    pub rubbed: Fix128,
    /// Lost otherwise, by name in the module's MODEL.
    pub lost: Fix128,
    /// Given by others: pushes, a hand.
    pub others: Fix128,
}

impl SplitLedger {
    fn with(&self, b: &SplitBall) -> Self {
        Self {
            split: self.split + b.split,
            rubbed: self.rubbed + b.rubbed,
            lost: self.lost + b.lost,
            others: self.others + b.others,
        }
    }
}

/// What the world's own step makes of a body when nobody else touches it, to the last bit.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Kept {
    speed: Vec3Fix,
    place: Vec3Fix,
}

/// The listed ball.
#[derive(Clone, Copy, Debug)]
struct Listed {
    id: u64,
    arms: SplitArms,
    ball: SplitBall,
    /// `None` before its first substep, and once the block has let it go for good
    kept: Option<Kept>,
    /// Length of its last substep, 0 before the first
    substep: Fix128,
    /// Gravity in its last substep, 0 before the first
    gravity: Fix128,
    /// The length or gravity changed while it touched or had a store: that no longer fits two units
    uneven: bool,
    /// It has touched the block, or a hand let it go there
    touched: bool,
    outside: Option<SplitOutside>,
    compared: bool,
    /// Gravity and whether the block is near balance under it: worked out again when it changes
    near: (Fix128, bool),
    /// Of its last substep: see [`super::SplitSaid::in_full`]
    in_full: u32,
    /// Of its last substep: see [`super::SplitSaid::halved`]
    halved: u32,
}

/// A block that a ball splits, as a resident of a world. It holds one ball at a time.
#[derive(Clone, Debug)]
pub struct SplitBlockParticipant {
    block: SplitBlock,
    top: Vec3Fix,
    digest: u64,
    /// Depth of the crack's tip (m)
    tip: Fix128,
    /// Balls that have touched it so far
    touches: u32,
    /// Of the balls before this one
    ledger: SplitLedger,
    listed: Option<Listed>,
    refusal: Option<SplitRefusal>,
    /// How it was reckoned, no part of what happened, so not stored
    in_full: u64,
    halved: u64,
}

/// Searches for the place where the ball touches that a frame of `substeps` is charged for, whatever
/// the block and whatever others do to the ball: the most found, plus headroom. A contact that is
/// read off is no search and is charged by [`reads_paid`].
///
/// Counted, the dearest frame takes 558, 653, 715 and 829 at 4, 5, 6 and 8 substeps. That is the
/// largest found over the 78,720 frames that are timed and 9,600 random ones: drops, pushes, balls set
/// down by hand, off the middle and sliding along. The lists are no bound, and a rarer frame may take
/// more.
#[must_use]
pub const fn looks_paid(substeps: usize) -> usize {
    substeps.saturating_mul(70).saturating_add(400)
}

/// Contacts read off that a frame of `substeps` is charged for: in the slit, while the crack goes,
/// the lean is looked for once for each place aside, and each contact follows from it.
///
/// Counted as for [`looks_paid`], 276, 338, 399 and 518 at 4, 5, 6 and 8 substeps, the largest found
/// over the same frames and no bound either.
#[must_use]
pub const fn reads_paid(substeps: usize) -> usize {
    substeps.saturating_mul(65).saturating_add(90)
}

fn far_away(place: [Fix128; 3]) -> bool {
    place.iter().any(|v| v.abs() > MAX_AWAY)
}

const fn gone(at: SplitPlace) -> bool {
    matches!(
        at,
        SplitPlace::Off | SplitPlace::Missed | SplitPlace::Through
    )
}

impl SplitBlockParticipant {
    /// The block of `config`, with the middle of its upper face at `top` (m). The slit runs along
    /// z, the arms give way along x.
    ///
    /// # Errors
    ///
    /// [`SplitBlockError`] for the first limit that is broken.
    pub fn new(config: &SplitBlockConfig, top: Vec3Fix) -> Result<Self, SplitBlockError> {
        let block = SplitBlock::new(config)?;
        let place = |v| held(v, MAX_PLACE).ok_or(SplitBlockError::Place);
        let top = Vec3Fix::new(place(top.x)?, place(top.y)?, place(top.z)?);
        let c = block.config();
        let mut f = Fnv::new();
        f.vec(top);
        for v in [
            c.arm,
            c.width,
            c.height,
            c.notch,
            c.notch_depth,
            c.cut,
            c.stiffness,
            c.toughness,
            c.density,
            c.strength,
            c.friction,
        ] {
            f.fix(v);
        }
        Ok(Self {
            block,
            top,
            digest: f.0,
            tip: c.cut,
            touches: 0,
            ledger: SplitLedger::default(),
            listed: None,
            refusal: None,
            in_full: 0,
            halved: 0,
        })
    }

    /// The block.
    #[must_use]
    pub const fn block(&self) -> &SplitBlock {
        &self.block
    }

    /// Depth of the crack's tip (m).
    #[must_use]
    pub const fn tip(&self) -> Fix128 {
        self.tip
    }

    /// Where the energy went.
    #[must_use]
    pub fn ledger(&self) -> SplitLedger {
        self.listed
            .as_ref()
            .map_or(self.ledger, |l| self.ledger.with(&l.ball))
    }

    /// The stable id of the listed ball.
    #[must_use]
    pub fn listed(&self) -> Option<u64> {
        self.listed.as_ref().map(|l| l.id)
    }

    /// The ball as the law has it. Before the first touch its place and speed are the world's.
    #[must_use]
    pub fn ball(&self) -> Option<&SplitBall> {
        self.listed.as_ref().map(|l| &l.ball)
    }

    /// The arms with the listed ball.
    #[must_use]
    pub fn arms(&self) -> Option<&SplitArms> {
        self.listed.as_ref().map(|l| &l.arms)
    }

    /// What the arms hold with the listed ball (J), 0 without one. With the ball's motion, its height,
    /// its [`SplitBall::store`] and the [`Self::ledger`] the energies add up.
    #[must_use]
    pub fn held_energy(&self) -> Fix128 {
        self.listed
            .as_ref()
            .filter(|l| !gone(l.ball.at))
            .map_or(Fix128::ZERO, |l| l.arms.energy_with(&l.ball))
    }

    /// How the arms are bent, `None` while no ball touches them.
    #[must_use]
    pub fn bend(&self) -> Option<SplitBend> {
        self.listed
            .as_ref()
            .filter(|l| !gone(l.ball.at) && l.touched)
            .and_then(|l| l.arms.bend_with(&l.ball))
    }

    /// Why the law doesn't claim where the listed ball ends, `None` while it does.
    #[must_use]
    pub fn outside(&self) -> Option<SplitOutside> {
        self.listed.as_ref().and_then(|l| l.outside)
    }

    /// Whether the law was held against arms with mass for this very drop. `false` changes no
    /// figure.
    #[must_use]
    pub fn compared(&self) -> bool {
        self.listed
            .as_ref()
            .is_some_and(|l| l.compared && l.outside.is_none())
    }

    /// Why the last substep was refused, `None` if it was not.
    #[must_use]
    pub const fn last_refusal(&self) -> Option<&SplitRefusal> {
        self.refusal.as_ref()
    }

    /// Ends of a way up that took the long search since this block was made: see
    /// [`super::SplitSaid::in_full`]. 0 in every case tried. It isn't in the stored state, and loading one
    /// leaves it as it is.
    #[must_use]
    pub const fn searched_in_full(&self) -> u64 {
        self.in_full
    }

    /// Places of contact found by halving, since closing in wasn't done after its 64 rounds: see
    /// [`super::SplitSaid::halved`]. 0 in every case tried. Kept like [`Self::searched_in_full`].
    #[must_use]
    pub const fn searched_by_halving(&self) -> u64 {
        self.halved
    }

    /// List the body with the stable id `ball` ([`crate::PhysicsWorld::body_stable_id`]), of `mass`
    /// (kg) and `radius` (m), with its centre at `place` now. Above the block it is thrown or
    /// falls. In the slit a hand lets it go there.
    ///
    /// # Errors
    ///
    /// [`SplitBlockError`]: `Listed` if the block has a ball already, `Place` over 4000 km away from
    /// the block, `Deep` where a hand can't let it go, or the first limit that is broken. Nothing is changed.
    pub fn add_ball(
        &mut self,
        ball: u64,
        mass: Fix128,
        radius: Fix128,
        place: Vec3Fix,
    ) -> Result<(), SplitBlockError> {
        if self.listed.is_some() {
            return Err(SplitBlockError::Listed);
        }
        let arms = self.block.with_ball(mass, radius)?;
        let [down, across, along] = self.seen(place);
        if far_away([down, across, along]) {
            return Err(SplitBlockError::Place);
        }
        let fresh = SplitBall {
            across,
            along,
            tip: self.tip,
            ..SplitBall::resting(down)
        };
        if self.in_the_slit(&arms, &fresh) && !arms.may_let_go(down, self.tip) {
            return Err(SplitBlockError::Deep);
        }
        self.listed = Some(Listed {
            id: ball,
            arms,
            ball: fresh,
            kept: None,
            substep: Fix128::ZERO,
            gravity: Fix128::ZERO,
            uneven: false,
            touched: false,
            outside: None,
            compared: false,
            near: (Fix128::ZERO, false),
            in_full: 0,
            halved: 0,
        });
        self.refusal = None;
        Ok(())
    }

    /// Take the ball off the list, `false` if it isn't on it. The arms close, what they held is
    /// booked as lost, and the crack stays.
    pub fn remove_ball(&mut self, ball: u64) -> bool {
        let Some(l) = self.listed.take_if(|l| l.id == ball) else {
            return false;
        };
        self.ledger = self.ledger.with(&l.ball);
        if !gone(l.ball.at) {
            self.ledger.lost = self.ledger.lost + l.arms.energy_with(&l.ball) + l.ball.store;
        }
        true
    }

    /// Depth, place across and place along of a place in the world.
    fn seen(&self, p: Vec3Fix) -> [Fix128; 3] {
        [self.top.y - p.y, p.x - self.top.x, p.z - self.top.z]
    }

    /// Whether a ball that hasn't touched yet is already past the edge, over the block's own face.
    fn in_the_slit(&self, arms: &SplitArms, b: &SplitBall) -> bool {
        let c = self.block.config();
        b.down > arms.first_at(b.across)
            && b.across.abs() <= c.arm
            && b.along.abs() <= c.width.half()
    }

    /// One substep of the ball: the force on it, `None` if it is left to the world.
    fn substep_of(
        &self,
        l: &mut Listed,
        body: &RigidBody,
        radius: Option<Fix128>,
        gravity: Vec3Fix,
        h: Fix128,
    ) -> Result<Option<Vec3Fix>, SplitReason> {
        let (zero, one) = (Fix128::ZERO, Fix128::ONE);
        (l.in_full, l.halved) = (0, 0);
        if gone(l.ball.at) && l.kept.is_none() {
            return Ok(None);
        }
        let (v, p) = (body.velocity, body.position);
        if [v.x, v.y, v.z].iter().any(|v| v.abs() > MAX_SPEED) {
            return Err(SplitReason::Range);
        }
        if gone(l.ball.at) {
            // a force chose the place at the end and not the speed: the speed follows once
            let kept = l.kept.take().map_or(v, |k| k.speed);
            let own = Vec3Fix::new(l.ball.speed_across, -l.ball.speed_down, l.ball.speed_along);
            return Ok(Some((own - kept) * (l.arms.mass() / h)));
        }
        if !gravity.x.is_zero() || !gravity.z.is_zero() {
            return Err(SplitReason::Gravity);
        }
        if body.gravity_scale != one {
            return Err(SplitReason::Scale);
        }
        if far_away(self.seen(p)) {
            return Err(SplitReason::Range);
        }
        let g = -gravity.y;
        let other_gravity = l.touched && l.gravity != g;
        let fall = SplitFall::new(&l.arms, g, h).map_err(|e| match e {
            SplitBlockError::Substep => SplitReason::Substep,
            _ => SplitReason::Gravity,
        })?;
        if past(l.arms.coarse_miss(h), SplitArms::MAX_MISS) {
            return Err(SplitReason::Coarse);
        }
        let heavy = one.checked_div(body.inv_mass).unwrap_or(zero) - l.arms.mass();
        if radius != Some(l.arms.radius()) || past(heavy.abs(), l.arms.mass() * SAME) {
            return Err(SplitReason::Ball);
        }

        // whether others changed anything since the last substep, compared to the last bit
        let pushed = l.kept.is_some_and(|k| k.speed != v || k.place != p);
        let mut push = [zero; 3];
        if l.touched {
            if let Some(k) = l.kept {
                let (by, moved) = (v - k.speed, p - k.place);
                if [moved.x, moved.y, moved.z]
                    .iter()
                    .any(|m| m.abs() > l.arms.radius())
                {
                    return Err(SplitReason::Moved);
                }
                push = [-by.y, by.x, by.z];
            }
        } else {
            [l.ball.down, l.ball.across, l.ball.along] = self.seen(p);
            [l.ball.speed_down, l.ball.speed_across, l.ball.speed_along] = [-v.y, v.x, v.z];
            if self.in_the_slit(&l.arms, &l.ball) {
                if l.kept.is_some() {
                    return Err(SplitReason::Moved);
                }
                if !l.ball.across.is_zero() {
                    return Err(SplitReason::Aside);
                }
                l.ball = fall
                    .put_at(l.ball.down, l.ball.along, self.tip)
                    .ok_or(SplitReason::Deep)?;
                l.touched = true;
                push = [-v.y, v.x, v.z];
            } else if l.ball.down > l.arms.first_at(l.ball.across) {
                // beside the block from the start
                l.ball.at = SplitPlace::Missed;
            }
        }
        if gone(l.ball.at) {
            l.kept = None;
            return Ok(None);
        }

        let before = l.ball;
        let began = l.touched && Self::touches_now(l);
        let said = fall.step(&mut l.ball, push);
        (l.in_full, l.halved) = (said.in_full, said.halved);
        let reached = before.down <= l.arms.first_at(before.across) && Self::touches_now(l);
        if !l.touched && !reached {
            // not there yet, or past the block: the world's own step, to the last bit
            let at = l.ball.at;
            l.ball = SplitBall { at, ..before };
            let (speed, place) = free_linear_substep(p, v, gravity, one, h);
            l.kept = place
                .filter(|_| !gone(at))
                .map(|place| Kept { speed, place });
            l.substep = h;
            l.gravity = g;
            return Ok(None);
        }

        let start = fall.approach(&before, push[0]);
        let counts = began || Self::touches_now(l) || !before.store.is_zero();
        let uneven = !l.substep.is_zero() && l.substep != h && counts;
        l.uneven |= uneven || (other_gravity && counts);
        if !l.uneven && l.ball.store > fall.store() {
            return Err(SplitReason::Range);
        }
        if !l.touched {
            l.compared = self.is_compared(l, &before, start.speed, g, h);
            l.touched = true;
        }
        if l.outside.is_none() {
            if l.near.0 != g {
                l.near = (g, l.arms.near_balance(g));
            }
            let off = |b: &SplitBall| !b.across.is_zero();
            let why = [
                reached && past(start.speed, l.arms.fastest(before.tip)),
                off(&before) || off(&l.ball),
                pushed || push != [zero; 3],
                uneven,
                l.near.1,
                reached && !l.arms.may_let_go(before.down + start.way, before.tip),
                said.shut,
                other_gravity,
            ];
            l.outside = SplitOutside::ALL
                .into_iter()
                .zip(why)
                .find_map(|(mark, is)| is.then_some(mark));
        }
        l.substep = h;
        l.gravity = g;

        let to = Vec3Fix::new(
            self.top.x + l.ball.across,
            self.top.y - l.ball.down,
            self.top.z + l.ball.along,
        );
        let per = one / h;
        let change = (to - p) * per - gravity * h - v;
        let force = change * (l.arms.mass() * per);
        // the world's own operations in the world's order
        let next = force
            .checked_scale(body.inv_mass)
            .and_then(|a| a.checked_scale(h))
            .map(|by| v + by)
            .map(|v| free_linear_substep(p, v, gravity, one, h));
        let Some((speed, Some(place))) = next else {
            return Err(SplitReason::Range);
        };
        l.kept = Some(Kept { speed, place });
        Ok(Some(force))
    }

    fn touches_now(l: &Listed) -> bool {
        match l.ball.at {
            SplitPlace::In | SplitPlace::Held => l.ball.down > l.arms.first_at(l.ball.across),
            SplitPlace::Jammed | SplitPlace::JammedAside => true,
            _ => false,
        }
    }

    /// Whether this drop is one of those the law was compared for, from the inputs and the touch.
    fn is_compared(&self, l: &Listed, b: &SplitBall, speed: Fix128, g: Fix128, h: Fix128) -> bool {
        let ratio = Fix128::from_ratio;
        let c = self.block.config();
        let same = |a: Fix128, b: Fix128| !past((a - b).abs(), b * SAME);
        let within = |a: Fix128, least: Fix128, most: Fix128| !past(least, a) && !past(a, most);
        same(c.arm, ratio(1, 100))
            && same(c.width, ratio(5, 1000))
            && same(c.height, ratio(3, 10))
            && same(c.notch, ratio(8325, 1_000_000))
            && same(c.notch_depth, ratio(15, 1000))
            && same(c.cut, ratio(19, 100))
            && same(c.stiffness, Fix128::from_int(1_820_000_000))
            && same(c.toughness, Fix128::from_int(380))
            && same(c.density, Fix128::from_int(1190))
            && same(l.arms.radius(), ratio(185, 10_000))
            && same(l.arms.mass(), ratio(2082, 10_000))
            && same(g, ratio(981, 100))
            && same(h, ratio(1, COMPARED_RATE))
            && within(c.friction, ratio(20, 100), ratio(26, 100))
            && within(speed, ratio(14, 10), Fix128::from_int(2))
            && self.touches == 0
            && [b.across, b.along, b.speed_across, b.speed_along]
                .iter()
                .all(|v| v.is_zero())
    }

    fn restored(&self, bytes: &[u8]) -> Result<Self, StateError> {
        let expected = match bytes.get(HEAD - 1) {
            Some(1) => HEAD + BALL_BYTES,
            _ => HEAD,
        };
        if bytes.len() != expected {
            return Err(StateError::Length {
                expected,
                found: bytes.len(),
            });
        }
        let wrong = StateError::InvalidValue;
        let mut r = Reader { bytes };
        if r.u32() != STATE_VERSION || r.u64() != self.digest {
            return Err(wrong);
        }
        let touches = r.u32();
        let tip = r.fix();
        let ledger = SplitLedger {
            split: r.fix(),
            rubbed: r.fix(),
            lost: r.fix(),
            others: r.fix(),
        };
        let has_ball = r.flag().ok_or(wrong)?;
        let c = self.block.config();
        if tip < c.cut || tip > c.height {
            return Err(wrong);
        }
        let mut made = Self {
            tip,
            touches,
            ledger,
            listed: None,
            refusal: None,
            ..self.clone()
        };
        if has_ball {
            let l = made.read_ball(&mut r).ok_or(wrong)?;
            if l.ball.tip != tip || (l.touched && touches == 0) || !made.can_be(&l) {
                return Err(wrong);
            }
            made.listed = Some(l);
        }
        Ok(made)
    }

    fn read_ball(&self, r: &mut Reader<'_>) -> Option<Listed> {
        let id = r.u64();
        let (mass, radius) = (r.fix(), r.fix());
        let arms = self.block.with_ball(mass, radius).ok()?;
        if arms.mass() != mass || arms.radius() != radius {
            return None;
        }
        let at = *PLACES.get(usize::from(r.u8()))?;
        let ball = SplitBall {
            at,
            down: r.fix(),
            across: r.fix(),
            along: r.fix(),
            speed_down: r.fix(),
            speed_across: r.fix(),
            speed_along: r.fix(),
            tip: r.fix(),
            store: r.fix(),
            split: r.fix(),
            rubbed: r.fix(),
            lost: r.fix(),
            others: r.fix(),
        };
        let has_kept = r.flag()?;
        let (speed, place) = (r.vec(), r.vec());
        let substep = r.fix();
        let gravity = r.fix();
        let uneven = r.flag()?;
        let touched = r.flag()?;
        let outside = match r.u8() {
            0 => None,
            n => Some(*SplitOutside::ALL.get(usize::from(n) - 1)?),
        };
        let compared = r.flag()?;
        Some(Listed {
            id,
            arms,
            ball,
            kept: has_kept.then_some(Kept { speed, place }),
            substep,
            gravity,
            uneven,
            touched,
            outside,
            compared,
            near: (Fix128::ZERO, false),
            in_full: 0,
            halved: 0,
        })
    }

    /// Whether a ball can be in this state: no state the step reaches is turned away.
    fn can_be(&self, l: &Listed) -> bool {
        let b = &l.ball;
        let c = self.block.config();
        let numbers = !far_away([b.down, b.across, b.along])
            && [b.speed_down, b.speed_across, b.speed_along]
                .iter()
                .all(|v| v.abs() <= MAX_SPEED.double())
            && !l.substep.is_negative()
            && l.substep <= Fix128::from_ratio(1, 240)
            && !l.gravity.is_negative()
            && l.gravity <= Fix128::from_int(1000);
        if !numbers || b.store.is_negative() {
            return false;
        }
        // before the first touch nothing is booked and nothing marked
        if !l.touched {
            return matches!(b.at, SplitPlace::Free | SplitPlace::Missed)
                && [b.store, b.split, b.rubbed, b.lost, b.others]
                    .iter()
                    .all(|v| v.is_zero())
                && l.outside.is_none()
                && !l.compared
                && !l.uneven;
        }
        if b.at == SplitPlace::Free || l.substep.is_zero() || (l.uneven && l.outside.is_none()) {
            return false;
        }
        if gone(b.at) {
            return b.store.is_zero() && (b.at != SplitPlace::Through || b.tip == c.height);
        }
        if l.kept.is_none() {
            return false;
        }
        let end = c.height - b.tip < c.arm * Fix128::from_int(LAST);
        if end && l.outside.is_none() {
            return false;
        }
        // balance follows from the place, and the tip is never short of it
        let lack = l.arms.tip_with(b) - b.tip;
        let fall = l.gravity * l.substep;
        let most = l.arms.mass() * fall * fall / Fix128::from_int(4);
        lack <= c.height * SAME && (l.uneven || !past(b.store, most))
    }
}

impl Participant for SplitBlockParticipant {
    fn kind(&self) -> ParticipantKind {
        SPLIT_BLOCK_PARTICIPANT_KIND
    }

    fn step_rule(&self) -> StepRule {
        StepRule::FollowSubstep
    }

    fn substep(&mut self, ctx: &mut SubstepCtx<'_>, h: Fix128) -> Result<(), ParticipantFault> {
        self.refusal = None;
        let Some(mut l) = self.listed else {
            return Ok(());
        };
        let Some(index) = ctx.body_index_of(l.id) else {
            // the body left the world
            self.remove_ball(l.id);
            return Ok(());
        };
        let body = ctx.bodies()[index];
        let gravity = ctx.gravity().unwrap_or(Vec3Fix::ZERO);
        let was = l.touched;
        match self.substep_of(&mut l, &body, ctx.body_radius(index), gravity, h) {
            Ok(force) => {
                if let Some(force) = force {
                    ctx.add_force(index, force)
                        .map_err(|_| ParticipantFault::OutOfRange)?;
                }
                if l.touched && !was {
                    self.touches = self.touches.saturating_add(1);
                }
                self.tip = l.ball.tip;
                self.in_full = self.in_full.saturating_add(u64::from(l.in_full));
                self.halved = self.halved.saturating_add(u64::from(l.halved));
                self.listed = Some(l);
                Ok(())
            }
            Err(reason) => {
                self.refusal = Some(SplitRefusal { reason, ball: l.id });
                Err(ParticipantFault::OutOfRange)
            }
        }
    }

    fn observe(&self, out: &mut ObservationSink) {
        out.push(SPLIT_BLOCK_OBS_TIP, self.tip);
        if let Some(l) = self.listed.as_ref().filter(|l| !gone(l.ball.at)) {
            out.push(SPLIT_BLOCK_OBS_DOWN, l.ball.down);
        }
    }

    fn write_state(&self, out: &mut Vec<u8>) {
        out.extend_from_slice(&STATE_VERSION.to_le_bytes());
        out.extend_from_slice(&self.digest.to_le_bytes());
        out.extend_from_slice(&self.touches.to_le_bytes());
        let l = &self.ledger;
        put_all(out, [self.tip, l.split, l.rubbed, l.lost, l.others]);
        out.push(u8::from(self.listed.is_some()));
        let Some(l) = &self.listed else {
            return;
        };
        out.extend_from_slice(&l.id.to_le_bytes());
        put_all(out, [l.arms.mass(), l.arms.radius()]);
        let b = &l.ball;
        let at = PLACES.iter().position(|p| *p == b.at).unwrap_or(0);
        out.push(at as u8);
        put_all(
            out,
            [
                b.down,
                b.across,
                b.along,
                b.speed_down,
                b.speed_across,
                b.speed_along,
                b.tip,
                b.store,
                b.split,
                b.rubbed,
                b.lost,
                b.others,
            ],
        );
        out.push(u8::from(l.kept.is_some()));
        let (v, p) = l
            .kept
            .map_or((Vec3Fix::ZERO, Vec3Fix::ZERO), |k| (k.speed, k.place));
        put_all(out, [v.x, v.y, v.z, p.x, p.y, p.z, l.substep, l.gravity]);
        out.push(u8::from(l.uneven));
        out.push(u8::from(l.touched));
        let mark = l
            .outside
            .and_then(|o| SplitOutside::ALL.iter().position(|m| *m == o))
            .map_or(0, |n| n + 1);
        out.push(mark as u8);
        out.push(u8::from(l.compared));
    }

    fn check_state(&self, bytes: &[u8]) -> Result<(), StateError> {
        self.restored(bytes).map(|_| ())
    }

    fn read_state(&mut self, bytes: &[u8]) {
        if let Ok(state) = self.restored(bytes) {
            *self = state;
        }
    }
}

// ---- the stored state ----

/// Payload layout version written by [`SplitBlockParticipant`].
const STATE_VERSION: u32 = 1;
/// Version, digest, touches, tip, ledger and the flag for a ball.
const HEAD: usize = 4 + 8 + 4 + 5 * 16 + 1;
/// Id, mass and radius, where it is, twelve figures, the kept speed and place with their flag,
/// substep and gravity, three flags and the mark.
const BALL_BYTES: usize = 8 + 2 * 16 + 1 + 12 * 16 + 1 + 6 * 16 + 2 * 16 + 4;

fn put_all<const N: usize>(out: &mut Vec<u8>, of: [Fix128; N]) {
    for f in of {
        out.extend_from_slice(&f.hi.to_le_bytes());
        out.extend_from_slice(&f.lo.to_le_bytes());
    }
}

/// Reads a payload whose length was checked; 0 past its end.
struct Reader<'a> {
    bytes: &'a [u8],
}

impl Reader<'_> {
    fn take<const N: usize>(&mut self) -> [u8; N] {
        let Some((first, rest)) = self.bytes.split_first_chunk::<N>() else {
            return [0; N];
        };
        self.bytes = rest;
        *first
    }

    fn u8(&mut self) -> u8 {
        self.take::<1>()[0]
    }

    fn u32(&mut self) -> u32 {
        u32::from_le_bytes(self.take())
    }

    fn u64(&mut self) -> u64 {
        u64::from_le_bytes(self.take())
    }

    fn fix(&mut self) -> Fix128 {
        let hi = i64::from_le_bytes(self.take());
        Fix128::from_raw(hi, self.u64())
    }

    fn vec(&mut self) -> Vec3Fix {
        Vec3Fix::new(self.fix(), self.fix(), self.fix())
    }

    fn flag(&mut self) -> Option<bool> {
        match self.u8() {
            0 => Some(false),
            1 => Some(true),
            _ => None,
        }
    }
}

#[cfg(test)]
#[path = "../../tests/analytic_split_resident.rs"]
mod analytic_split_resident_oracle;
