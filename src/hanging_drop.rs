//! How much of a liquid hangs under an edge, and how much of it falls.
//!
//! The law of [`crate::particle::ParticleSystem::step_with_held_drops`]: a [`HoldRule`] says for every underside the
//! largest drop that hangs there and the part of it that falls once it is passed.
//!
//! # MODEL — the weight that hangs and the weight that falls
//!
//! **Equations.** Lengths are measured in capillary lengths `a = √(γ / (ρ g))`, masses in `ρ a³`; `θ` is the contact
//! angle.
//! - Level flat underside: `W(θ)`, the largest pendant drop of the Young-Laplace equation that meets the plane at `θ`
//!   (14.5 at 30°, 8.0 at 60°, 3.4 at 90°). Its foot has the radius `f(θ)` (2.30, 1.50, 0.84). Both are tables of the
//!   integrated equation, linear between entries (0.04 % and 0.01 % at worst).
//! - Round underside of radius `r`: `W(θ) exp(−(0.32 cos θ + 0.64) ln(r) / (r − 1))` (Zhang, Tambe and Pan 2025,
//!   eq. 6), the smaller radius where there are two, with `r` below 0.04 taken as 0.04.
//! - Declared tip, a level flat end of radius `R`: the largest drop of the Young-Laplace equation on it, a table.
//! - What falls from a tip: `m = 2π R γ f / g` with `f(R / (√2 a))` of Harkins and Brown 1919, Table VIII, linear
//!   between entries (0.1 % at worst). Their `a² = 2γ / (ρ g)` is twice ours. The rest stays.
//!
//! *The radius read from a distance field.* In the level plane through the place, `d` is the mean distance at two
//! opposite points `l = f(θ) a` away. For a round underside `r = (l² − d²) / (2 d)`, exact for any `l`. Eight points
//! give the direction of the narrow side, `atan2(d₄₅ − d₁₃₅, d₀ − d₉₀) / 2`, two more there give `r`, and two at
//! `l / 2` only the name of the case ([`LimitBasis`]).
//!
//! **Units.** SI: `γ` N/m, `ρ` kg/m³, lengths m, masses kg.
//!
//! **Conservation.** The law splits a mass in two and loses nothing: the rest is the mass less what falls.
//!
//! **Valid range.** Contact angles of 1° to 90°, tips of 0.424 to 2.546 `a`; `l` within the reach of the field.
//!
//! **Approximations.**
//! - The round undersides rest on one preprint, a mean of 10 % from its measurements for `r` from 0.04 to 12.55,
//!   simulated for 1° to 90° and measured for 0° to 70°.
//! - A sharp level edge reads `r = 0.75 l`, a sharp right-angled corner `0.35 l`. Those are choices, not measured
//!   values, and are named [`LimitBasis::ChosenEdge`].
//! - The share that falls is measured on tips only and assumed elsewhere: that of the tip with the same limit, and of
//!   the nearest tip (0.93 or 0.62) where no tip has it.
//! - Where both radii are finite the limit is off by up to a quarter at 12.55 `a` and 5 % at 100 `a`.
//! - The narrow side is sought from four directions. Where the foot reaches past a flat bar by a tenth of its radius only,
//!   its direction is missed by up to 11° and the limit reads up to 3.5 % high.
//! - A drop is a mass at a point: no neck, no satellites, no swinging, no evaporation.
//!
//! **Validation.** `tests/analytic_particle_held_drops.rs`: `what_falls_from_a_tip_is_what_was_weighed` (41 weighed
//! drops of water and benzene), `plate_and_tip_limits_are_the_largest_drops_of_young_and_laplace`,
//! `the_limit_follows_the_narrow_side_whatever_way_it_is_turned`, `a_sharp_edge_is_the_named_choice`,
//! `a_slowly_changing_shape_changes_the_limit_slowly`.
//!
//! **Tiers.** L0 only.

use crate::math::{Fix128, Vec3Fix};

/// What a liquid and its contact with the solids decide for
/// [`crate::particle::ParticleSystem::step_with_held_drops`].
///
/// The particles' `mass` is the mass of the liquid (kg). The limit of a drop is read from the target's distance field at
/// two offsets, the foot radius `l` of the largest drop under a plate (1.5 capillary lengths at 60°, 4.1 mm for water)
/// and `l / 2`. **A field that reads too short there makes the limit too large**: compare the field with the true
/// distance at both offsets. A small `held_slope` needs short steps: at 0.02 and 1/60 s a parcel can run over the short
/// stretch that would hold it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HoldRule {
    surface_tension: Fix128,
    density: Fix128,
    held_slope: Fix128,
    reach: Fix128,
    max_held: usize,
    /// largest drop under a plate, in capillary lengths cubed
    plate: Fix128,
    /// radius of its foot, in capillary lengths
    foot: Fix128,
    /// `0.32 cos θ + 0.64`
    decay: Fix128,
}

/// Why a rule, a target or a step is refused; nothing was moved.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum HoldRefusal {
    /// The surface tension is not positive.
    SurfaceTension,
    /// The density is not positive.
    Density,
    /// The contact angle is outside 1 to 90 degrees.
    ContactAngle,
    /// The slope a drop is held on is not in 0 to 1, both excluded.
    HeldSlope,
    /// The reach is not positive.
    Reach,
    /// The system has no gravity, so nothing hangs.
    Gravity,
    /// `max_travel` is not positive.
    MaxTravel,
    /// `held` has another length than `targets`.
    Targets,
    /// The declared tip of this target is outside 0.424 to 2.546 capillary lengths.
    Tip(usize),
    /// This target answers only occupied or free, so no radius can be read.
    Query(usize),
    /// The foot of a drop is wider than `max_travel`, the reach of the fields.
    Foot,
    /// The landing part of the step refused.
    Landing(crate::particle::LandingRefusal),
}

impl core::fmt::Display for HoldRefusal {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::SurfaceTension => f.write_str("the surface tension is not positive"),
            Self::Density => f.write_str("the density is not positive"),
            Self::ContactAngle => f.write_str("the contact angle is outside 1 to 90 degrees"),
            Self::HeldSlope => f.write_str("the held slope is not between 0 and 1"),
            Self::Reach => f.write_str("the reach is not positive"),
            Self::Gravity => f.write_str("there is no gravity, so nothing hangs"),
            Self::MaxTravel => f.write_str("max_travel is not positive"),
            Self::Targets => f.write_str("there is not one holding per target"),
            Self::Tip(t) => write!(
                f,
                "the tip of target {t} is outside 0.424 to 2.546 capillary lengths"
            ),
            Self::Query(t) => write!(f, "target {t} gives no distance, so nothing hangs on it"),
            Self::Foot => f.write_str("the foot of a drop is wider than max_travel"),
            Self::Landing(r) => write!(f, "{r}"),
        }
    }
}

/// How a target holds the parcels on it.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Holding {
    /// Parcels run off and drip, as in [`crate::particle::ParticleSystem::step_with_run_off`].
    #[default]
    Drips,
    /// Drops hang, their limit read from the field.
    Field,
    /// Drops hang as on a level flat-ended tip of this radius (m).
    Tip(Fix128),
}

/// Where a point of a moving target's surface lies after the step.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Carried {
    /// It lies here now.
    To(Vec3Fix),
    /// That surface no longer exists.
    Gone,
}

/// Where the limit of a held drop comes from.
///
/// A flat bar narrower than about 0.7 `l` (one capillary length at 60°) may read as a round rod of 0.5 to 0.6 of its
/// width, so [`Self::ChosenEdge`] is not always named there.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LimitBasis {
    /// A level flat underside, or one hollow or flat within what the field can be read to.
    Plate,
    /// A round underside of the radius read from the field.
    Round,
    /// An edge or corner sharper than the drop is wide: the limit is a choice, not a measured value.
    ChosenEdge,
    /// The tip the caller declared.
    Tip,
}

/// Largest drop under a level plate in 1e-4 capillary lengths cubed, at contact angles of 1, 2, 4, .. 90 degrees.
const PLATE_LIMIT: [i64; 46] = [
    189558, 189313, 188377, 186900, 184945, 182567, 179820, 176750, 173398, 169805, 166004, 162028,
    157906, 153664, 149327, 144915, 140450, 135949, 131429, 126905, 122391, 117900, 113442, 109028,
    104668, 100369, 96140, 91987, 87915, 83931, 80038, 76240, 72542, 68945, 65452, 62065, 58785,
    55612, 52548, 49593, 46746, 44007, 41375, 38849, 36428, 34110,
];
/// Radius of its foot in 1e-4 capillary lengths, at the same angles.
const PLATE_FOOT: [i64; 46] = [
    31889, 31585, 30970, 30345, 29720, 29091, 28464, 27839, 27220, 26601, 25989, 25382, 24782,
    24185, 23595, 23012, 22435, 21864, 21298, 20739, 20187, 19640, 19099, 18565, 18036, 17514,
    16998, 16488, 15985, 15487, 14997, 14512, 14033, 13561, 13096, 12637, 12184, 11738, 11300,
    10867, 10442, 10023, 9613, 9208, 8812, 8423,
];
/// Largest drop on a tip in 1e-4 capillary lengths cubed, tip radius 0.42 capillary lengths and up in steps of 0.05.
const TIP_LIMIT: [i64; 44] = [
    19985, 22386, 24855, 27396, 30016, 32716, 35498, 38364, 41314, 44347, 47464, 50661, 53938,
    57291, 60719, 64218, 67785, 71416, 75107, 78853, 82650, 86493, 90376, 94294, 98240, 102208,
    106193, 110187, 114182, 118172, 122149, 126104, 130031, 133919, 137760, 141546, 145266, 148912,
    152473, 155939, 159300, 162545, 165663, 168644,
];
/// Harkins and Brown 1919, Table VIII: the share `f` in 1e-4, `r / a` (their `a`) from 0.30 to 1.80 in steps of 0.05.
const FALLS: [i64; 31] = [
    7050, 6901, 6762, 6634, 6519, 6417, 6328, 6253, 6198, 6147, 6102, 6065, 6036, 6013, 5997, 5988,
    5987, 5992, 6003, 6003, 6048, 6081, 6116, 6156, 6198, 6241, 6281, 6323, 6368, 6412, 6460,
];

/// The entry of `table` (1e-4) at the position `at`, linear between entries, the ends beyond them
fn linear(table: &[i64], at: Fix128) -> Fix128 {
    let last = table.len() - 1;
    let entry = |i: usize| Fix128::from_ratio(table[i], 10_000);
    if at.is_negative() {
        return entry(0);
    }
    let i = usize::try_from(at.hi).unwrap_or(last);
    if i >= last {
        return entry(last);
    }
    let part = at - Fix128::from_int(i as i64);
    entry(i) + (entry(i + 1) - entry(i)) * part
}

/// The liquid's scales under one gravity
#[derive(Clone, Copy, Debug)]
pub(crate) struct Scale {
    /// the capillary length (m)
    length: Fix128,
    /// the mass of one capillary length cubed (kg)
    mass: Fix128,
    /// the foot radius `l` of the largest drop under a plate (m)
    pub(crate) foot: Fix128,
}

impl HoldRule {
    /// A rule from the liquid's surface tension (N/m), its density (kg/m³), the cosine of its contact angle, the
    /// slope (a sine) below which a drop is held, the reach of a drop (m) and the number of drops held at most.
    ///
    /// No two drops of a target hang closer than `reach` when they form. Two natural values: `0.7476 · 2π√2 a`
    /// (18.1 mm for water), whose mean spacing is the fastest growing wave of a film under a plate, and `2 f(θ) a`,
    /// where two feet touch (8 mm for water at 60°).
    ///
    /// `max_held` counts the drops of all targets together: while that many hang, a parcel that would begin a new one
    /// drips off instead.
    ///
    /// # Errors
    ///
    /// The value that is out of range.
    pub fn new(
        surface_tension: Fix128,
        density: Fix128,
        contact_cosine: Fix128,
        held_slope: Fix128,
        reach: Fix128,
        max_held: usize,
    ) -> Result<Self, HoldRefusal> {
        let positive = |x: Fix128| x > Fix128::ZERO;
        if !positive(surface_tension) {
            return Err(HoldRefusal::SurfaceTension);
        }
        if !positive(density) {
            return Err(HoldRefusal::Density);
        }
        if contact_cosine.is_negative() || contact_cosine > (Fix128::PI.div_int(180)).cos() {
            return Err(HoldRefusal::ContactAngle);
        }
        if !positive(held_slope) || held_slope >= Fix128::ONE {
            return Err(HoldRefusal::HeldSlope);
        }
        if !positive(reach) {
            return Err(HoldRefusal::Reach);
        }
        let sine = (Fix128::ONE - contact_cosine * contact_cosine).sqrt();
        let degrees = Fix128::atan2(sine, contact_cosine) * Fix128::from_int(180) / Fix128::PI;
        // entries at 1, 2, 4, 6, .. degrees
        let two = Fix128::from_int(2);
        let at = if degrees < two {
            degrees - Fix128::ONE
        } else {
            degrees.half()
        };
        Ok(Self {
            surface_tension,
            density,
            held_slope,
            reach,
            max_held,
            plate: linear(&PLATE_LIMIT, at),
            foot: linear(&PLATE_FOOT, at),
            decay: contact_cosine * Fix128::from_ratio(32, 100) + Fix128::from_ratio(64, 100),
        })
    }

    /// The slope (a sine) below which a drop is held.
    #[must_use]
    pub const fn held_slope(&self) -> Fix128 {
        self.held_slope
    }

    /// The reach of a held drop (m).
    #[must_use]
    pub const fn reach(&self) -> Fix128 {
        self.reach
    }

    /// The number of drops held at most, over all targets together.
    #[must_use]
    pub const fn max_held(&self) -> usize {
        self.max_held
    }

    /// The scales under this gravity, `None` without one
    pub(crate) fn scale(&self, gravity: Vec3Fix) -> Option<Scale> {
        let g = gravity.length();
        if g.is_zero() {
            return None;
        }
        let per_length = self.surface_tension / g;
        let length = (per_length / self.density).sqrt();
        Some(Scale {
            length,
            mass: per_length * length,
            foot: self.foot * length,
        })
    }

    /// The radius of a ball of this mass (m)
    pub(crate) fn radius(&self, mass: Fix128) -> Fix128 {
        let ball = Fix128::PI * Fix128::from_int(4) * self.density;
        crate::math_util::cbrt_fix(mass * Fix128::from_int(3) / ball)
    }

    /// The largest mass on a level tip of radius `r` (m), `None` outside the weighed range
    pub(crate) fn tip_limit(scale: Scale, r: Fix128) -> Option<Fix128> {
        let r = r / scale.length;
        let theirs = r / Fix128::from_int(2).sqrt();
        if theirs < Fix128::from_ratio(3, 10) || theirs > Fix128::from_ratio(18, 10) {
            return None;
        }
        let at = (r - Fix128::from_ratio(42, 100)) * Fix128::from_int(20);
        Some(scale.mass * linear(&TIP_LIMIT, at))
    }

    /// The largest mass under a level round underside of radius `r` (m), a flat or hollow one for `None`
    pub(crate) fn round_limit(&self, scale: Scale, r: Option<Fix128>) -> Fix128 {
        let plate = scale.mass * self.plate;
        let Some(r) = r else { return plate };
        let r = (r / scale.length).max(Fix128::from_ratio(4, 100));
        let off = r - Fix128::ONE;
        // ln(r) / (r - 1), by its series where the quotient loses its digits
        let x = if off.abs() < Fix128::from_ratio(1, 1 << 20) {
            Fix128::ONE - off.half()
        } else {
            r.ln() / off
        };
        plate * (-(self.decay * x)).exp()
    }

    /// The mass that falls once the limit is passed: the share of the tip with the same limit, of the nearest tip
    /// where none has it
    pub(crate) fn falls(scale: Scale, limit: Fix128) -> Fix128 {
        let w = limit / scale.mass;
        let entry = |i: usize| Fix128::from_ratio(TIP_LIMIT[i], 10_000);
        let i = (1..TIP_LIMIT.len() - 1)
            .find(|&i| w < entry(i))
            .unwrap_or(TIP_LIMIT.len() - 1);
        let at = Fix128::from_int(i as i64 - 1) + (w - entry(i - 1)) / (entry(i) - entry(i - 1));
        let root = Fix128::from_int(2).sqrt();
        let r = (Fix128::from_ratio(42, 100) + at.div_int(20)).clamp(
            root * Fix128::from_ratio(3, 10),
            root * Fix128::from_ratio(18, 10),
        );
        let hangs = linear(
            &TIP_LIMIT,
            (r - Fix128::from_ratio(42, 100)) * Fix128::from_int(20),
        );
        let share = linear(
            &FALLS,
            (r / root - Fix128::from_ratio(3, 10)) * Fix128::from_int(20),
        );
        limit * (Fix128::TWO_PI * r * share / hangs)
    }
}

/// The radius of the underside at a place (`None`: flat or hollow) and the name of the case. `distance` is the signed
/// distance of the point this far from the place in the level plane, `None` when the field refused a read; `floor` is
/// the distance below which the field says nothing
pub(crate) fn read_underside(
    distance: impl Fn(Vec3Fix) -> Option<Fix128>,
    down: Vec3Fix,
    l: Fix128,
    floor: Fix128,
) -> Option<(Option<Fix128>, LimitBasis)> {
    let across = if down.x.abs() < Fix128::from_ratio(6, 10) {
        Vec3Fix::UNIT_X
    } else {
        Vec3Fix::UNIT_Z
    };
    let e1 = (across - down * across.dot(down)).normalize();
    let e2 = down.cross(e1);
    let mean = |n: Vec3Fix, s: Fix128| Some((distance(n * s)? + distance(n * -s)?).half());
    let slant = Fix128::from_ratio(1, 2).sqrt();
    let d0 = mean(e1, l)?;
    let d90 = mean(e2, l)?;
    let d45 = mean((e1 + e2) * slant, l)?;
    let d135 = mean((e2 - e1) * slant, l)?;
    let (s, c) = Fix128::atan2(d45 - d135, d0 - d90).half().sin_cos();
    let narrow = e1 * c + e2 * s;
    let d = mean(narrow, l)?;
    if d <= floor {
        return Some((None, LimitBasis::Plate));
    }
    let radius = |d: Fix128, s: Fix128| (s * s - d * d).max(Fix128::ZERO) / d.double();
    let r = radius(d, l);
    // at half the offset a round underside is a quarter as far: named only where that can still be read
    if d <= floor * Fix128::from_int(8) {
        return Some((Some(r), LimitBasis::Round));
    }
    let half = l.half();
    let near = mean(narrow, half)?;
    let round = near > floor && {
        let n = radius(near, half);
        n >= r * Fix128::from_ratio(3, 4) && n <= r * Fix128::from_ratio(133, 100)
    };
    let basis = if round {
        LimitBasis::Round
    } else {
        LimitBasis::ChosenEdge
    };
    Some((Some(r), basis))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rule(cosine: Fix128) -> Result<HoldRule, HoldRefusal> {
        let (one, part) = (Fix128::ONE, Fix128::from_ratio(1, 5));
        HoldRule::new(one, one, cosine, part, one, 8)
    }

    /// At 90 degrees the rule has the last entries of both tables; a unit liquid under unit gravity has unit scales.
    #[test]
    fn the_last_entries_belong_to_ninety_degrees() {
        let r = rule(Fix128::ZERO).expect("90 degrees");
        let near = |a: Fix128, b: i64| {
            let off = (a - Fix128::from_ratio(b, 10_000)).abs();
            assert!(off < Fix128::from_ratio(1, 1_000_000), "{b}");
        };
        near(r.plate, 34_110);
        near(r.foot, 8_423);
        let s = r.scale(Vec3Fix::UNIT_X).expect("a gravity");
        near(s.length, 10_000);
        near(s.mass, 10_000);
        assert!(r.scale(Vec3Fix::ZERO).is_none());
        assert_eq!(r.round_limit(s, None), r.plate * s.mass);
        // the round form goes over into the plate's without a step at a radius of one length
        let at = |n: i64| r.round_limit(s, Some(Fix128::from_ratio(n, 1 << 22)));
        let (below, one, above) = (at((1 << 22) - 8), at(1 << 22), at((1 << 22) + 8));
        assert!(below < one && one < above);
        assert_eq!(
            (r.held_slope(), r.reach(), r.max_held()),
            (Fix128::from_ratio(1, 5), Fix128::ONE, 8)
        );
    }

    /// A tip outside the weighed range has no limit, and every refusal says something of its own.
    #[test]
    fn what_is_out_of_range_is_named() {
        let s = rule(Fix128::ZERO)
            .expect("90 degrees")
            .scale(Vec3Fix::UNIT_X)
            .expect("a gravity");
        for (r, has) in [((42, 100), false), ((43, 100), true), ((255, 100), false)] {
            let limit = HoldRule::tip_limit(s, Fix128::from_ratio(r.0, r.1));
            assert_eq!(limit.is_some(), has, "{r:?}");
        }
        assert_eq!(rule(Fix128::ONE), Err(HoldRefusal::ContactAngle));
        assert_eq!(rule(Fix128::NEG_ONE), Err(HoldRefusal::ContactAngle));
        let all = [
            HoldRefusal::SurfaceTension,
            HoldRefusal::Density,
            HoldRefusal::ContactAngle,
            HoldRefusal::HeldSlope,
            HoldRefusal::Reach,
            HoldRefusal::Gravity,
            HoldRefusal::MaxTravel,
            HoldRefusal::Targets,
            HoldRefusal::Tip(3),
            HoldRefusal::Query(3),
            HoldRefusal::Foot,
            HoldRefusal::Landing(crate::particle::LandingRefusal::ProbeChanged {
                target: 3,
                point: Vec3Fix::ZERO,
            }),
        ];
        let mut said: Vec<_> = all.iter().map(|r| format!("{r}")).collect();
        said.sort();
        said.dedup();
        assert_eq!(said.len(), all.len());
    }
}
