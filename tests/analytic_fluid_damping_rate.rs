//! Damping of the fluid against its closed form `v(T) = v0 exp(-k T)`, `k` the
//! [`FluidConfig::damping_rate`] in 1/s.
//!
//! Scene: two particles farther apart than the kernel radius, no gravity, no walls, so no
//! stage other than the damping changes a velocity. One second is cut into 60 or 120 `step`
//! calls of 1 or 4 substeps; the result must be the closed form in every cut.
#![allow(
    clippy::disallowed_methods,
    reason = "analytic reference: f64 closed form exp(-k T) for the damped free block"
)]

use alice_physics_core::fluid::{
    DampingRate, Fluid, FluidConfig, FluidSdfStepRefusal, FluidStepRefusal, NegativeDampingRate,
};
use alice_physics_core::math::{Fix128, Vec3Fix};

/// One unit in the last place of `Fix128`
const ULP: f64 = 1.0 / 18_446_744_073_709_551_616.0;
/// Initial velocities along x in 1/8 m/s (exact in `Fix128`; under half a metre of travel, so
/// the neighbour grid stays small)
const V0: [i64; 2] = [1, -3];
/// The cuts of one second: steps per second, substeps per step
const CUTS: [(i64, usize); 4] = [(60, 1), (60, 4), (120, 1), (120, 4)];

fn pair(rate: DampingRate, substeps: usize) -> Fluid {
    let config = FluidConfig {
        substeps,
        gravity: Vec3Fix::ZERO,
        damping_rate: rate,
        ..FluidConfig::default()
    };
    // 1 m apart, 5 kernel radii, and they move apart
    let mut fluid = Fluid::new(vec![Vec3Fix::from_int(1, 0, 0), Vec3Fix::ZERO], config);
    for (v, v0) in fluid.velocities.iter_mut().zip(V0) {
        *v = Vec3Fix::new(Fix128::from_ratio(v0, 8), Fix128::ZERO, Fix128::ZERO);
    }
    fluid
}

/// What `substeps` recomputations `(x + v h - x) / h` may move one velocity by: two
/// roundings of at most one ulp each, the first divided by `h = 1 / (hz substeps)`
fn recomputed(hz: i64, substeps: usize) -> f64 {
    let n = substeps as f64;
    n * ULP * (hz as f64).mul_add(n, 1.0)
}

/// oracle (closed form): after one second the velocity is `v0 exp(-k)` whatever the cut.
/// Bound: `hz` steps, each moving it by [`recomputed`] and by a factor off by at most
/// `(k + 2) ulp` relative (`dt` is off by one ulp, so `k dt` by `k` ulp; the product and
/// `exp` add one each), plus 4 f64 epsilons for the reference.
#[test]
fn the_velocity_decays_as_the_closed_form_at_any_step_rate() {
    let mut compared = 0;
    for rate in [
        Fix128::from_ratio(3, 5),
        Fix128::from_int(2),
        Fix128::from_int(10),
    ] {
        let k = rate.to_f64();
        for (hz, substeps) in CUTS {
            let mut fluid = pair(DampingRate::new(rate).expect("positive"), substeps);
            for _ in 0..hz {
                fluid
                    .step(Fix128::from_ratio(1, hz))
                    .expect("no solid in this fluid");
            }
            for (i, v0) in V0.iter().enumerate() {
                let v0 = *v0 as f64 / 8.0;
                let got = fluid.velocities[i].x.to_f64();
                let want = v0 * (-k).exp();
                let bound = hz as f64 * (recomputed(hz, substeps) + (k + 2.0) * v0.abs() * ULP)
                    + 4.0 * f64::EPSILON * v0.abs();
                let diff = (got - want).abs();
                println!(
                    "k {k} /s, {hz} Hz, {substeps} substeps: {got:.15} m/s, closed {want:.15}, |d| {diff:.2e}, bound {bound:.2e}"
                );
                assert!(
                    diff <= bound,
                    "k {k} /s, {hz} Hz, {substeps} substeps, particle {i}: {got} vs {want}"
                );
                compared += 1;
            }
        }
    }
    assert_eq!(compared, 24);
}

/// oracle (conservation): the ledger's damping stage is the momentum the step removed, as
/// read from the velocities, and it is not zero
#[test]
fn the_damping_stage_is_the_change_of_the_velocities() {
    for (hz, substeps) in CUTS {
        let mut fluid = pair(
            DampingRate::new(Fix128::from_int(2)).expect("positive"),
            substeps,
        );
        for step in 0..10 {
            let sum = |f: &Fluid| f.velocities[0].x + f.velocities[1].x;
            let before = sum(&fluid);
            fluid
                .step(Fix128::from_ratio(1, hz))
                .expect("no solid in this fluid");
            let change = sum(&fluid) - before;
            let stage = fluid.step_momentum().damping.x;
            // the sum starts at -1/4 m/s and is damped towards zero
            assert!(stage > Fix128::ZERO, "step {step}: stage {stage:?}");
            let diff = (change - stage).to_f64().abs();
            assert!(
                diff <= 2.0 * recomputed(hz, substeps),
                "{hz} Hz, {substeps} substeps, step {step}: change {change:?}, stage {stage:?}"
            );
        }
    }
}

/// The default is no damping: the stage is exactly zero and one second keeps the velocity
/// to the rounding of its recomputation
#[test]
fn the_default_config_does_not_damp() {
    assert_eq!(FluidConfig::default().damping_rate, DampingRate::NONE);
    for (hz, substeps) in CUTS {
        let mut fluid = pair(FluidConfig::default().damping_rate, substeps);
        for _ in 0..hz {
            fluid
                .step(Fix128::from_ratio(1, hz))
                .expect("no solid in this fluid");
            assert_eq!(fluid.step_momentum().damping, Vec3Fix::ZERO);
        }
        for (v, v0) in fluid.velocities.iter().zip(V0) {
            let diff = (v.x - Fix128::from_ratio(v0, 8)).to_f64().abs();
            assert!(
                diff <= hz as f64 * recomputed(hz, substeps),
                "{hz} Hz, {substeps} substeps: {v:?}"
            );
        }
    }
}

/// A negative rate cannot be built, down to the smallest one; zero and above keep their value
#[test]
fn a_negative_rate_is_refused() {
    for bad in [Fix128::from_raw(-1, u64::MAX), -Fix128::ONE] {
        assert_eq!(DampingRate::new(bad), Err(NegativeDampingRate(bad)));
    }
    for rate in [Fix128::ZERO, Fix128::from_raw(0, 1), Fix128::from_int(10)] {
        assert_eq!(
            DampingRate::new(rate).map(DampingRate::per_second),
            Ok(rate)
        );
    }
    assert_eq!(DampingRate::new(Fix128::ZERO), Ok(DampingRate::NONE));
    assert_eq!(DampingRate::NONE.kept_over(Fix128::ONE), Fix128::ONE);
}

/// A step of no length, or of one ulp backwards, is refused before anything is written, by
/// both entries: with a rate `k > 0` a negative `dt` would scale every velocity by
/// `exp(+k |dt|)`, adding energy, and the stage would record it as damping
#[test]
fn a_step_of_no_or_negative_length_is_refused_with_nothing_written() {
    let rate = DampingRate::new(Fix128::from_int(3)).expect("a loss");
    let back_one_ulp = Fix128::from_raw(-1, u64::MAX);
    assert!(back_one_ulp < Fix128::ZERO && back_one_ulp + Fix128::from_raw(0, 1) == Fix128::ZERO);
    for dt in [Fix128::ZERO, back_one_ulp] {
        for sdf in [false, true] {
            let mut fluid = pair(rate, 2);
            // one step first, so the stage sums the refused step must keep are not zero
            fluid.step(Fix128::from_ratio(1, 60)).expect("no solids");
            let before = (
                fluid.positions.clone(),
                fluid.velocities.clone(),
                fluid.step_momentum(),
            );
            assert_ne!(before.2.damping, Vec3Fix::ZERO, "the first step damped");
            if sdf {
                assert_eq!(
                    fluid.step_with_sdf(dt, &[]),
                    Err(FluidSdfStepRefusal::NonPositiveDt(dt)),
                    "dt {dt:?}"
                );
            } else {
                assert_eq!(
                    fluid.step(dt),
                    Err(FluidStepRefusal::NonPositiveDt(dt)),
                    "dt {dt:?}"
                );
            }
            let after = (
                fluid.positions.clone(),
                fluid.velocities.clone(),
                fluid.step_momentum(),
            );
            assert!(
                after == before,
                "dt {dt:?}, with sdf {sdf}: nothing written"
            );
        }
    }
}
