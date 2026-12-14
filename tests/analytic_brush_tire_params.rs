//! A brush tyre is built only with positive slip stiffnesses.
//!
//! Derivation (oracle, from the brush law the module documents): at zero slip
//! the force's slopes are `∂F_x/∂κ = C_κ` and `∂F_y/∂tan α = −C_α`, and in
//! the adhesion region (`λ = |b| / d < 1`, `b = (C_κ κ μ_ys, C_α tan α μ_xs)`)
//! the force is `C_κ κ / (1 + κ) · shape` and `−C_α tan α / (1 + κ) · shape`
//! with `shape > 0`. A tyre opposes its slip only when both stiffnesses are
//! positive: `C = 0` gives no force at small slip on that axis (a wheel that
//! cannot brake or corner), `C < 0` a force along the slip (a braked wheel
//! that pushes the car forward). So `try_new` refuses `C_κ ≤ 0` and
//! `C_α ≤ 0`, naming the axis and the value (longitudinal checked first),
//! and accepts the smallest positive value on each axis.
//!
//! Author: Moroya Sakamoto

use alice_physics_core::math::Fix128;
use alice_physics_core::vehicle_dynamics::tire::{BrushTire, BrushTireError, TireAxis};

/// One unit in the last place of `Fix128`.
const ULP: Fix128 = Fix128::from_raw(0, 1);

/// The passenger-car stiffnesses (`C_κ` 80 kN, `C_α` 60 kN), written out here.
fn car() -> (Fix128, Fix128) {
    (Fix128::from_int(80_000), Fix128::from_int(60_000))
}

#[test]
fn the_passenger_car_is_built_and_reads_back_its_stiffnesses() {
    let (k, a) = car();
    let t = BrushTire::try_new(k, a).expect("both positive");
    assert_eq!(t, BrushTire::passenger_car());
    assert_eq!(
        (t.longitudinal_stiffness(), t.cornering_stiffness()),
        (k, a)
    );
}

#[test]
fn the_smallest_positive_stiffness_is_accepted_on_each_axis() {
    let (k, a) = car();
    for (x, y) in [(ULP, a), (k, ULP), (ULP, ULP)] {
        let t = BrushTire::try_new(x, y).expect("positive");
        assert_eq!(
            (t.longitudinal_stiffness(), t.cornering_stiffness()),
            (x, y)
        );
    }
}

#[test]
fn a_stiffness_that_is_not_positive_is_refused_by_axis_and_value() {
    let (k, a) = car();
    let bad = [
        Fix128::ZERO,
        -ULP,
        Fix128::from_int(-1),
        Fix128::from_raw(i64::MIN, 0),
    ];
    let mut compared = 0;
    for v in bad {
        assert_eq!(
            BrushTire::try_new(v, a),
            Err(BrushTireError::StiffnessNotPositive {
                axis: TireAxis::Longitudinal,
                stiffness: v
            }),
            "C_kappa = {}",
            v.to_f64()
        );
        assert_eq!(
            BrushTire::try_new(k, v),
            Err(BrushTireError::StiffnessNotPositive {
                axis: TireAxis::Lateral,
                stiffness: v
            }),
            "C_alpha = {}",
            v.to_f64()
        );
        compared += 2;
    }
    assert_eq!(compared, 8);
}

#[test]
fn the_longitudinal_stiffness_is_checked_first() {
    let got = BrushTire::try_new(Fix128::from_int(-2), Fix128::ZERO);
    assert_eq!(
        got,
        Err(BrushTireError::StiffnessNotPositive {
            axis: TireAxis::Longitudinal,
            stiffness: Fix128::from_int(-2)
        })
    );
}

#[test]
fn the_refusal_names_the_axis_and_the_value() {
    let e = BrushTireError::StiffnessNotPositive {
        axis: TireAxis::Lateral,
        stiffness: Fix128::from_int(-3),
    };
    assert_eq!(
        e.to_string(),
        "lateral slip stiffness C = -3 is not positive"
    );
    let e = BrushTireError::StiffnessNotPositive {
        axis: TireAxis::Longitudinal,
        stiffness: Fix128::ZERO,
    };
    assert_eq!(
        e.to_string(),
        "longitudinal slip stiffness C = 0 is not positive"
    );
    let _: &dyn std::error::Error = &e;
}
