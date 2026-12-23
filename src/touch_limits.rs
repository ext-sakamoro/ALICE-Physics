//! Limits on how a layered touch playback moves its bodies: how often a body's centre turns back within a second,
//! and how far it goes from rest. A playback beyond them is found by [`check`](crate::touch_limits::check); [`within_limits`](crate::touch_limits::within_limits) weakens only the
//! top layer's drags until the whole playback passes.
//!
//! # MODEL — reversals with hysteresis and a displacement bound on body centres, and weakening by scaling drags
//!
//! **Equations.** A body's centre is the mean of its particles `c = (1/N) Σ xᵢ`
//! ([`crate::touch_layers::TouchBodies::centre`]), its rest centre the mean of its rest shape. Per axis, a reversal
//! is counted when the centre, having moved one way, comes back at least `min_swing` from the last extreme
//! (`Swing::feed`: hysteresis, so a jitter smaller than `min_swing` is not counted); the first direction is taken
//! when the centre first moves `min_swing` from rest. The count in a window is the most reversals whose steps lie
//! within `steps_per_second` of each other (`Swing::worst_window`); a body violates the rate when that count on any
//! axis exceeds `max_reversals_per_second`, and the distance when `|c − c_rest|² > d_max²` at any step while it is
//! active ([`check`](crate::touch_limits::check), over the steps of [`crate::touch_layers::replay_with`] without
//! their state digests: a check returns no recording). Weakening ([`within_limits`](crate::touch_limits::within_limits)): every drag `to` of the top layer becomes `a + s (to − a)`, `a`
//! the grab point of its span (`scaled`), for `s` in 3/4, 1/2, 3/8, 1/4, 1/8, 1/16, 1/32, the first `s` at which the
//! whole layered playback passes; the lower layers are never changed.
//!
//! **Units.** Positions, `min_swing` and `d_max` m; steps counts, `steps_per_second` 1/s; `s` dimensionless. Every
//! quantity is `Fix128` (Q64.64).
//!
//! **Conservation.** Not applicable: the limits observe a playback and change no state; weakening changes the
//! input (the top layer's drags), not the law.
//!
//! **Range.** `steps_per_second ≥ 1`, `min_swing ≥ 0`, `d_max ≥ 0`, else [`crate::touch_layers::LayerError::BadLimits`]
//! ([`TouchLimits::new`](crate::touch_limits::TouchLimits::new)). With `min_swing = 0` every change of direction counts. Only active bodies are observed
//! (a body at rest is at its rest centre). When the lower layers alone are beyond the limits, or 1/32 does not pass,
//! [`within_limits`](crate::touch_limits::within_limits) returns `None` (weakening the top layer cannot help). A drag outside any span (no grab before
//! it) is left as it is.
//!
//! **Approximations.** The centre stands for the body (a body that deforms without moving its centre is not
//! counted); reversals are per axis, not along the path; the rate window is a sliding count of reversal steps;
//! weakening is a fixed ladder, not a search for the largest passing scale; scaled drags go back on the 2⁻¹⁶ grid.
//!
//! **Validation.** `tests/analytic_touch_limits.rs::a_shake_faster_than_the_limit_is_found_and_weakened_until_it_passes`
//! `::a_pull_beyond_the_distance_is_weakened_until_it_passes`
//! `::a_safe_log_passes_unchanged_at_scale_one`
//! `::a_lower_layer_beyond_the_limits_cannot_be_fixed_by_weakening_the_top`
//! `::weakening_leaves_a_lower_layer_on_the_same_body_at_full_strength`
//! `::a_jitter_under_the_swing_is_not_a_reversal`
//! `::reversals_are_counted_in_any_one_second_window`
//! `::limits_out_of_range_are_refused`
//!
//! **Tiers.** L0 only.

#[cfg(not(feature = "std"))]
use alloc::vec;
#[cfg(not(feature = "std"))]
use alloc::vec::Vec;

use crate::cloth::Cloth;
use crate::input_log::InputLog;
use crate::math::Fix128;
use crate::touch::{Hand, Touch};
use crate::touch_layers::{mean, observe_with, LayerError, PlaybackConfig, TouchBodies};

/// How a playback may move its bodies
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TouchLimits {
    max_reversals_per_second: usize,
    max_displacement: Fix128,
    min_swing: Fix128,
    steps_per_second: u64,
}

impl TouchLimits {
    /// At most `max_reversals_per_second` reversals of a body centre per axis in any `steps_per_second` steps (a
    /// reversal counts once the centre comes back `min_swing` m from its last extreme), and no centre farther than
    /// `max_displacement` m from rest.
    ///
    /// # Errors
    ///
    /// [`LayerError::BadLimits`] for `steps_per_second = 0` or a negative distance or swing.
    pub fn new(
        max_reversals_per_second: usize,
        max_displacement: Fix128,
        min_swing: Fix128,
        steps_per_second: u64,
    ) -> Result<Self, LayerError> {
        if steps_per_second == 0 || max_displacement.is_negative() || min_swing.is_negative() {
            return Err(LayerError::BadLimits);
        }
        Ok(Self {
            max_reversals_per_second,
            max_displacement,
            min_swing,
            steps_per_second,
        })
    }
}

/// What a playback did beyond the limits
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Violation {
    /// A body's centre turned back too often within one second
    TooFast {
        /// The body
        body: usize,
        /// Reversals in its worst one-second window, on its worst axis
        reversals: usize,
    },
    /// A body's centre went too far from rest
    TooFar {
        /// The body
        body: usize,
    },
}

/// One axis of one body's centre: the steps of its reversals
struct Swing {
    extreme: Fix128,
    rising: Option<bool>,
    reversals: Vec<u64>,
}

impl Swing {
    fn new(x: Fix128) -> Self {
        Self {
            extreme: x,
            rising: None,
            reversals: Vec::new(),
        }
    }

    fn feed(&mut self, step: u64, x: Fix128, min_swing: Fix128) {
        match self.rising {
            None => {
                if (x - self.extreme).abs() >= min_swing && x != self.extreme {
                    self.rising = Some(x > self.extreme);
                    self.extreme = x;
                }
            }
            Some(true) if x > self.extreme => self.extreme = x,
            Some(false) if x < self.extreme => self.extreme = x,
            Some(up) => {
                if (self.extreme - x).abs() >= min_swing && x != self.extreme {
                    self.reversals.push(step);
                    self.rising = Some(!up);
                    self.extreme = x;
                }
            }
        }
    }

    fn worst_window(&self, steps_per_second: u64) -> usize {
        let mut worst = 0;
        let mut first = 0;
        for (i, &s) in self.reversals.iter().enumerate() {
            while s - self.reversals[first] >= steps_per_second {
                first += 1;
            }
            worst = worst.max(i + 1 - first);
        }
        worst
    }
}

/// Whether a centre `d` from rest is farther than the reach (`|d|² > d_max²`; exactly `d_max` is within)
fn beyond_reach(d: crate::math::Vec3Fix, reach_squared: Fix128) -> bool {
    d.dot(d) > reach_squared
}

/// Every way the layered playback of `layers` (lowest first, the top last) on `cloths` goes beyond `limits`, body
/// by body (empty when it is within them).
///
/// # Errors
///
/// As [`crate::touch_layers::replay`].
pub fn check(
    cloths: &[Cloth],
    hand: &Hand,
    layers: &[InputLog<Touch>],
    config: PlaybackConfig,
    limits: &TouchLimits,
) -> Result<Vec<Violation>, LayerError> {
    let mut watch = Watch::new(cloths, limits);
    observe_with(cloths, hand, layers, config, |step, bodies| {
        watch.see(step, bodies);
    })?;
    Ok(watch.violations())
}

/// The centres of a playback's bodies against the limits, step by step
struct Watch<'a> {
    limits: &'a TouchLimits,
    rest: Vec<crate::math::Vec3Fix>,
    swings: Vec<[Swing; 3]>,
    far: Vec<bool>,
}

impl<'a> Watch<'a> {
    fn new(cloths: &[Cloth], limits: &'a TouchLimits) -> Self {
        let rest: Vec<_> = cloths
            .iter()
            .map(|c| mean(c.rest_positions()).unwrap_or(crate::math::Vec3Fix::ZERO))
            .collect();
        Self {
            limits,
            swings: rest
                .iter()
                .map(|r| [Swing::new(r.x), Swing::new(r.y), Swing::new(r.z)])
                .collect(),
            far: vec![false; rest.len()],
            rest,
        }
    }

    /// The bodies after `step`
    fn see(&mut self, step: u64, bodies: &TouchBodies) {
        let min_swing = self.limits.min_swing;
        let reach_squared = self.limits.max_displacement * self.limits.max_displacement;
        for &b in bodies.active() {
            let Some(c) = bodies.centre(b) else { continue };
            self.swings[b][0].feed(step, c.x, min_swing);
            self.swings[b][1].feed(step, c.y, min_swing);
            self.swings[b][2].feed(step, c.z, min_swing);
            if beyond_reach(c - self.rest[b], reach_squared) {
                self.far[b] = true;
            }
        }
    }

    /// What went beyond the limits, body by body
    fn violations(&self) -> Vec<Violation> {
        let mut out = Vec::new();
        for (b, axes) in self.swings.iter().enumerate() {
            let reversals = axes
                .iter()
                .map(|s| s.worst_window(self.limits.steps_per_second))
                .max()
                .unwrap_or(0);
            if reversals > self.limits.max_reversals_per_second {
                out.push(Violation::TooFast { body: b, reversals });
            }
            if self.far[b] {
                out.push(Violation::TooFar { body: b });
            }
        }
        out
    }
}

/// `log` with every drag brought toward the point its span was grabbed at by `scale`
fn scaled(log: &InputLog<Touch>, scale: Fix128) -> InputLog<Touch> {
    let mut out = InputLog::new();
    let mut anchor = None;
    for (step, touch) in log.entries() {
        let t = match *touch {
            Touch::Grab { at, .. } => {
                anchor = Some(at);
                *touch
            }
            Touch::Drag { to } => match anchor {
                Some(a) => Touch::drag(a + (to - a) * scale),
                None => *touch,
            },
            Touch::Release => {
                anchor = None;
                *touch
            }
        };
        // the steps are those of a log already in order, so recording cannot fail
        let _ = out.record(*step, t);
    }
    out
}

/// The scales tried, strongest first
const LADDER: [(i64, i64); 7] = [(3, 4), (1, 2), (3, 8), (1, 4), (1, 8), (1, 16), (1, 32)];

/// The top layer of `layers` (the last) weakened until the whole playback is within `limits`: every top-layer drag
/// is brought toward its span's grab point by 3/4, then 1/2, 3/8, 1/4, 1/8, 1/16, 1/32, the lower layers left at
/// full strength. Returns the top layer to send and the scale used (1 when it already passes), or `None` when the
/// lower layers alone go beyond the limits or 1/32 does not pass.
///
/// # Errors
///
/// As [`check`].
pub fn within_limits(
    cloths: &[Cloth],
    hand: &Hand,
    layers: &[InputLog<Touch>],
    config: PlaybackConfig,
    limits: &TouchLimits,
) -> Result<Option<(InputLog<Touch>, Fix128)>, LayerError> {
    let mut all = layers.to_vec();
    let top = all.pop().unwrap_or_default();
    all.push(top.clone());
    if check(cloths, hand, &all, config, limits)?.is_empty() {
        return Ok(Some((top, Fix128::ONE)));
    }
    if let Some(last) = all.last_mut() {
        *last = InputLog::new();
    }
    if !check(cloths, hand, &all, config, limits)?.is_empty() {
        return Ok(None);
    }
    for (num, den) in LADDER {
        let s = Fix128::from_ratio(num, den);
        let weaker = scaled(&top, s);
        if let Some(last) = all.last_mut() {
            last.clone_from(&weaker);
        }
        if check(cloths, hand, &all, config, limits)?.is_empty() {
            return Ok(Some((weaker, s)));
        }
    }
    Ok(None)
}

#[cfg(test)]
mod tests {
    //! The two thresholds at their boundaries: a swing of exactly `min_swing` counts and one ulp less does not
    //! (the first direction and a reversal alike); a centre exactly `d_max` from rest is within and one ulp farther
    //! is beyond. Oracle: the MODEL section's `≥ min_swing` and `|c − c_rest|² > d_max²`, with values chosen so
    //! every product is exact in `Fix128`.

    use super::{beyond_reach, check, mean, Swing, TouchLimits, Violation, Watch};
    use crate::input_log::InputLog;
    use crate::math::{Fix128, Vec3Fix};
    use crate::touch::Touch;
    use crate::touch_layers::digest_free_tests::{config, hand, layers, sheets, BODIES};
    use crate::touch_layers::{replay_with, PlaybackConfig};

    const ULP: Fix128 = Fix128::from_raw(0, 1);

    /// The steps of the reversals of a centre going 0 → `up` → `up − back` with hysteresis `min_swing`
    fn reversals(up: Fix128, back: Fix128, min_swing: Fix128) -> Vec<u64> {
        let mut s = Swing::new(Fix128::ZERO);
        s.feed(1, up, min_swing);
        s.feed(2, up - back, min_swing);
        s.reversals
    }

    #[test]
    fn a_swing_of_exactly_min_swing_counts_and_one_ulp_less_does_not() {
        let m = Fix128::from_ratio(1, 32);
        // a reversal: out by m, back by exactly m / by m − ulp
        assert_eq!(reversals(m, m, m), vec![2]);
        assert_eq!(reversals(m, m - ULP, m), Vec::<u64>::new());
        // the first direction: out by exactly m is taken (so the way back counts), by m − ulp is not
        assert_eq!(reversals(m - ULP, m, m), Vec::<u64>::new());
        let mut s = Swing::new(Fix128::ZERO);
        s.feed(1, m, m);
        assert_eq!(s.rising, Some(true));
        let mut s = Swing::new(Fix128::ZERO);
        s.feed(1, m - ULP, m);
        assert_eq!(s.rising, None);
    }

    #[test]
    fn a_centre_exactly_d_max_from_rest_is_within_and_one_ulp_farther_is_beyond() {
        let d_max = Fix128::from_ratio(1, 2);
        let reach_squared = d_max * d_max;
        let at = |x: Fix128| Vec3Fix::new(x, Fix128::ZERO, Fix128::ZERO);
        assert!(!beyond_reach(at(d_max), reach_squared));
        assert!(!beyond_reach(at(-d_max), reach_squared));
        assert!(beyond_reach(at(d_max + ULP), reach_squared));
        assert!(!beyond_reach(Vec3Fix::ZERO, Fix128::ZERO));
        // 2⁻³² squared is one ulp (2⁻⁶⁴), the least distance the square can tell from zero
        assert!(beyond_reach(at(Fix128::from_raw(0, 1 << 32)), Fix128::ZERO));
    }

    /// Every step is looked at: a body pulled away for good, `d_max` between its distances after two steps in a row,
    /// is beyond at the last step of the playback only. Found with that step as the last, and nothing with the
    /// playback one step shorter, for each step of the pull in turn (odd and even). Oracle: the distances after
    /// each step of the playback with digests
    #[test]
    fn a_centre_beyond_d_max_at_the_last_step_only_is_found_whichever_step_that_is() {
        const STEPS: u64 = 24;
        let cloths = &sheets()[..1];
        let half = Fix128::from_ratio(1, 2);
        let pull = |steps: u64| {
            let at = |s: u64| {
                let x = Fix128::from_ratio(i64::try_from(s).expect("small"), 50);
                Vec3Fix::new(half + x, Fix128::ZERO, half)
            };
            let mut l = InputLog::new();
            l.record(0, Touch::grab(0, at(0))).expect("in order");
            for s in 1..steps {
                l.record(s, Touch::drag(at(s))).expect("in order");
            }
            let c = PlaybackConfig::new(
                steps,
                Fix128::from_ratio(1, 60),
                1,
                Fix128::from_ratio(1, 65_536),
            );
            (vec![l], c.expect("config"))
        };
        let rest = mean(cloths[0].rest_positions()).expect("particles");
        let (logs, c) = pull(STEPS);
        let mut from_rest = Vec::new();
        replay_with(cloths, &hand(), &logs, c, |_, b| {
            from_rest.push(b.centre(0).expect("body") - rest);
        })
        .expect("with digests");
        let mut found_at = Vec::new();
        for (last, w) in (1..STEPS).zip(from_rest.windows(2)) {
            let d_max = (w[0].x + w[1].x) * half;
            assert!(
                w[0].dot(w[0]) < d_max * d_max && d_max * d_max < w[1].dot(w[1]),
                "the body does not move away at step {last}"
            );
            let limits =
                TouchLimits::new(100, d_max, Fix128::from_ratio(1, 32), 60).expect("limits");
            let (logs, c) = pull(last);
            let before = check(cloths, &hand(), &logs, c, &limits).expect("check");
            assert_eq!(before, [], "one step before step {last}");
            let (logs, c) = pull(last + 1);
            let found = check(cloths, &hand(), &logs, c, &limits).expect("check");
            assert_eq!(found, [Violation::TooFar { body: 0 }], "step {last}");
            found_at.push(last);
        }
        assert_eq!(found_at, (1..STEPS).collect::<Vec<_>>());
    }

    /// [`check`] steps the playback without its digests; the same watch over the playback with them finds the same
    /// violations, over limits from none allowed to none reached, and on a log that touches nothing
    #[test]
    fn the_violations_are_those_of_the_playback_with_digests() {
        let cloths = sheets();
        let still = vec![InputLog::new(); 3];
        let (mut with_violations, mut without_violations) = (0, 0);
        let mut kinds = (0, 0);
        for logs in [&layers(), &still] {
            for turns in [0, 2, 4, 100] {
                for reach in [0, 10, 20, 500] {
                    let limits = TouchLimits::new(
                        turns,
                        Fix128::from_ratio(reach, 100),
                        Fix128::from_ratio(1, 32),
                        60,
                    )
                    .expect("limits");
                    let mut watch = Watch::new(&cloths, &limits);
                    replay_with(&cloths, &hand(), logs, config(), |s, b| watch.see(s, b))
                        .expect("with digests");
                    let expected = watch.violations();
                    let found = check(&cloths, &hand(), logs, config(), &limits).expect("check");
                    assert_eq!(found, expected, "turns {turns}, reach {reach} cm");
                    for v in &found {
                        match v {
                            Violation::TooFast { .. } => kinds.0 += 1,
                            Violation::TooFar { .. } => kinds.1 += 1,
                        }
                    }
                    if found.is_empty() {
                        without_violations += 1;
                    } else {
                        with_violations += 1;
                    }
                }
            }
        }
        println!("scenes with / without a violation: {with_violations} / {without_violations}, too fast / too far: {kinds:?}");
        // 16 limits on each log: the still log never violates; the moving one does unless both limits are out of reach
        assert_eq!(with_violations + without_violations, 32);
        assert!(without_violations > 16, "no moving scene passed");
        assert!(with_violations > 0);
        assert!(kinds.0 > 0 && kinds.1 >= BODIES, "{kinds:?}");
    }
}
