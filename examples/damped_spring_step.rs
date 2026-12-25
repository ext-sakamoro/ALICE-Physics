//! One exact step of a damped spring, below, at and above critical damping.
//!
//! A mass 1 m from rest is let go; `DampedSpringStep` carries it 1 s in steps of 1/60 s and
//! in one step of 1 s. Both follow the closed form, so the step's length changes nothing.
//!
//! Run: `cargo run --example damped_spring_step --features std`

use alice_physics_core::damped_spring::{DampedSpringError, DampedSpringStep};
use alice_physics_core::det_math::{exp64, sqrt64};
use alice_physics_core::math::Fix128;

/// `steps` steps of `1 / steps` s from 1 m at rest: the place and the velocity after 1 s.
fn after_one_second(
    omega_sq: Fix128,
    gamma: Fix128,
    steps: u32,
) -> Result<(Fix128, Fix128), DampedSpringError> {
    let step = DampedSpringStep::try_new(omega_sq, gamma, Fix128::from_ratio(1, i64::from(steps)))?;
    let (mut e, mut v) = (Fix128::ONE, Fix128::ZERO);
    for _ in 0..steps {
        (e, v) = step.advance(e, v, Fix128::ZERO);
    }
    Ok((e, v))
}

fn main() -> Result<(), DampedSpringError> {
    // ω = 6 rad/s; γ = 2 ζ ω; the closed form of the place after 1 s
    let omega_sq = Fix128::from_int(36);
    let r = sqrt64(27.0);
    let (cos_r, sin_r) = (0.465_114_051_692_853, -0.885_250_766_121_023);
    let (slow, fast) = (-3.0, -12.0);
    let cases = [
        ("ζ = 0.5 ", 6, exp64(-3.0) * (cos_r + 3.0 / r * sin_r)),
        ("ζ = 1   ", 12, 7.0 * exp64(-6.0)),
        (
            "ζ = 1.25",
            15,
            (slow * exp64(fast) - fast * exp64(slow)) / (slow - fast),
        ),
    ];
    for (name, gamma, exact) in cases {
        let gamma = Fix128::from_int(gamma);
        let (many, _) = after_one_second(omega_sq, gamma, 60)?;
        let (one, _) = after_one_second(omega_sq, gamma, 1)?;
        println!(
            "[damped_spring_step] {name}: 60 steps {:+.9} m, 1 step {:+.9} m, closed form {exact:+.9} m",
            many.to_f64(),
            one.to_f64()
        );
        // 1e-9 is the last digit printed; the rounding of 60 steps stays far below it
        assert!((many.to_f64() - exact).abs() < 1e-9);
        assert!((one.to_f64() - exact).abs() < 1e-9);
    }

    // a spring that would push away from rest is refused
    match after_one_second(-omega_sq, Fix128::ZERO, 60) {
        Err(DampedSpringError::NegativeStiffness) => {
            println!("[damped_spring_step] ω² = −36: refused");
        }
        other => panic!("a negative stiffness was not refused: {other:?}"),
    }
    Ok(())
}
