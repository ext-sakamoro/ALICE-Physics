//! A Magic Formula tyre is built only inside the sign condition the module's
//! MODEL (保存則) derives for it: per axis `B > 0`, `0 < C ≤ 2`, `E ≤ 1`.
//!
//! Derivation (oracle, from `f(s) = sin(C atan(B s − E (B s − atan(B s))))`):
//! the inner argument `B s − E (B s − atan(B s))` keeps the sign of `s` when
//! `B > 0` (so `B s` has it) and `E ≤ 1` (`B s − atan(B s)` has the sign of
//! `s` and a magnitude below `|B s|`, so subtracting at most one of it leaves
//! the sign); `atan` of it lies in `(−π/2, π/2)` with that sign, and `C` in
//! `(0, 2]` keeps `C atan(…)` in `(−π, π)` with that sign, where `sin` keeps
//! it too. Outside, the force can turn with the slip: `B ≤ 0` flips or zeroes
//! the argument, `C ≤ 0` flips it, `C > 2` lets `C atan(…)` pass `π` at large
//! slip, `E > 1` lets the inner argument change sign at large slip. So
//! `try_new` refuses each of those, naming the coefficient, its axis and the
//! value, and accepts the edges `C = 2`, `E = 1` and the smallest positive
//! `B`. The order of the checks (`B`, `C`, `E`, longitudinal before lateral)
//! is the doc's.
//!
//! Author: Moroya Sakamoto

use alice_physics_core::math::Fix128;
use alice_physics_core::vehicle_dynamics::tire::{
    MagicFormulaTire, MagicFormulaTireError, TireAxis,
};

/// The passenger-car coefficients (`B_x 10, C_x 1.9, E_x 0.97, B_y 8,
/// C_y 1.3, E_y −1`), written out here.
fn car() -> [Fix128; 6] {
    [
        Fix128::from_int(10),
        Fix128::from_ratio(19, 10),
        Fix128::from_ratio(97, 100),
        Fix128::from_int(8),
        Fix128::from_ratio(13, 10),
        Fix128::from_int(-1),
    ]
}

fn build(p: [Fix128; 6]) -> Result<MagicFormulaTire, MagicFormulaTireError> {
    MagicFormulaTire::try_new(p[0], p[1], p[2], p[3], p[4], p[5])
}

/// The coefficients with index `i` replaced by `v`.
fn with(i: usize, v: Fix128) -> [Fix128; 6] {
    let mut p = car();
    p[i] = v;
    p
}

/// One unit in the last place of `Fix128`.
const ULP: Fix128 = Fix128::from_raw(0, 1);

#[test]
fn the_passenger_car_is_built_and_reads_back_its_coefficients() {
    let t = build(car()).expect("inside the condition");
    assert_eq!(t, MagicFormulaTire::passenger_car());
    let got = [t.b_x(), t.c_x(), t.e_x(), t.b_y(), t.c_y(), t.e_y()];
    assert_eq!(got, car());
}

#[test]
fn the_edges_of_the_condition_are_accepted() {
    let two = Fix128::from_int(2);
    for (i, v) in [
        (0, ULP),
        (3, ULP),
        (1, two),
        (4, two),
        (2, Fix128::ONE),
        (5, Fix128::ONE),
        (1, ULP),
        (4, ULP),
    ] {
        assert!(build(with(i, v)).is_ok(), "coefficient {i} = {v:?}");
    }
}

#[test]
fn each_coefficient_outside_the_condition_is_refused_by_name() {
    use MagicFormulaTireError::{CurvatureOverOne, ShapeOutOfRange, StiffnessNotPositive};
    let two = Fix128::from_int(2);
    let mut cases = Vec::new();
    for (axis, base) in [(TireAxis::Longitudinal, 0), (TireAxis::Lateral, 3)] {
        for b in [Fix128::ZERO, -ULP, Fix128::from_int(-10)] {
            cases.push((base, b, StiffnessNotPositive { axis, b }));
        }
        for c in [
            Fix128::ZERO,
            -ULP,
            Fix128::from_int(-1),
            two + ULP,
            Fix128::from_int(3),
        ] {
            cases.push((base + 1, c, ShapeOutOfRange { axis, c }));
        }
        for e in [Fix128::ONE + ULP, two] {
            cases.push((base + 2, e, CurvatureOverOne { axis, e }));
        }
    }
    assert_eq!(cases.len(), 20, "every class on both axes");
    for (i, v, want) in cases {
        assert_eq!(build(with(i, v)), Err(want), "coefficient {i} = {v:?}");
    }
}

#[test]
fn the_first_coefficient_outside_is_the_one_named() {
    let bad = [
        Fix128::ZERO,
        Fix128::ZERO,
        Fix128::from_int(2),
        Fix128::ZERO,
        Fix128::ZERO,
        Fix128::from_int(2),
    ];
    let order = [
        MagicFormulaTireError::StiffnessNotPositive {
            axis: TireAxis::Longitudinal,
            b: Fix128::ZERO,
        },
        MagicFormulaTireError::ShapeOutOfRange {
            axis: TireAxis::Longitudinal,
            c: Fix128::ZERO,
        },
        MagicFormulaTireError::CurvatureOverOne {
            axis: TireAxis::Longitudinal,
            e: Fix128::from_int(2),
        },
        MagicFormulaTireError::StiffnessNotPositive {
            axis: TireAxis::Lateral,
            b: Fix128::ZERO,
        },
        MagicFormulaTireError::ShapeOutOfRange {
            axis: TireAxis::Lateral,
            c: Fix128::ZERO,
        },
        MagicFormulaTireError::CurvatureOverOne {
            axis: TireAxis::Lateral,
            e: Fix128::from_int(2),
        },
    ];
    // fix the bad coefficients one by one in check order: the next is named
    let mut p = bad;
    for (i, want) in order.into_iter().enumerate() {
        assert_eq!(build(p), Err(want), "after fixing {i} coefficient(s)");
        p[i] = car()[i];
    }
    assert!(build(p).is_ok());
}

#[test]
fn the_refusal_text_names_the_axis_the_coefficient_and_the_value() {
    let got = build(with(5, Fix128::from_int(2))).unwrap_err().to_string();
    assert_eq!(got, "lateral curvature factor E = 2 is over 1");
    let got = build(with(0, Fix128::from_int(-1)))
        .unwrap_err()
        .to_string();
    assert_eq!(got, "longitudinal stiffness factor B = -1 is not positive");
    let got = build(with(1, Fix128::from_int(3))).unwrap_err().to_string();
    assert_eq!(got, "longitudinal shape factor C = 3 is not in (0, 2]");
}
