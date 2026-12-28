#!/usr/bin/env bash
# Mutations of the time of impact of two spheres whose squares pass the number
# range (src/ccd.rs): the wrapping form in front of everything, which gives a
# hit to bodies passing 107 to 140 m apart (P1); the wrapping discriminant
# alone, behind the swept boxes (P2); the boxes without the radii, without the
# movement of one body, with the wrong sign, or blind to a path that goes
# through (P3-P6, P17); the path difference with the wrong sign (P7, P8); the
# terms of the discriminant exchanged or not rounded (P9, P10); lengths whose
# squares do not fit given no hit, judged wrongly at the start, beside, or at
# the end of the step, or given a normal that wraps (P11-P16); the wrapping
# discriminant only where the discriminant itself passes the range, which lets
# a small sphere through a large moving one (P18).
#
# Leaving out the call of the box comparison is not listed: the quadratic
# gives the same answer without it, the boxes only save its work.
#
# Each runs through scripts/mutant_probe.py (exact test name, base run first)
# and prints
#
#   MUT|<name>|<test>|exit=<code>|<KILLED|SURVIVED|UNVIABLE|NOTHING|BAD_MUTATION|BASE_FAILED|NOT_RESTORED>
#
# and the script exits 0 only when every probe is KILLED and 18 lines were
# printed. Run from the repository root:
#
#   bash scripts/ccd_far_mutants.sh
#
# Author: Moroya Sakamoto
set -u
cd "$(dirname "$0")/.." || exit 9

verdict() {
    case "$1" in
        0) echo KILLED ;; 2) echo SURVIVED ;; 3) echo UNVIABLE ;; 4) echo NOTHING ;;
        5) echo BAD_MUTATION ;; 6) echo BASE_FAILED ;; 7) echo NOT_RESTORED ;; 8) echo KILLED_BY_OTHER_PANIC ;; *) echo "EXIT_$1" ;;
    esac
}
fail=0
count=0
probe() { # name file test from to cargo-args...
    local name=$1 file=$2 test=$3 from=$4 to=$5
    shift 5
    # shellcheck disable=SC2068
    python3 scripts/mutant_probe.py --file "$file" --from "$from" --to "$to" --base \
        -- --locked --profile ci-test $@ "$test" -- --exact > "/tmp/mut-$name.log" 2>&1
    local rc=$?
    echo "MUT|$name|$test|exit=$rc|$(verdict "$rc")"
    count=$((count + 1))
    [ "$rc" = 0 ] || fail=1
}

probe P1_the_wrapping_form src/ccd.rs \
    bodies_passing_a_hundred_metres_apart_fly_straight_on \
    $'    if swept_boxes_apart(position, movement, radius) {\n        return None;\n    }' \
    $'    let (p, v, r) = (center_b - center_a, vel_b - vel_a, radius_a + radius_b);\n    let (a, b) = (v.dot(v), p.dot(v).double());\n    let d = b * b - Fix128::from_int(4) * a * (p.dot(p) - r * r);\n    if !a.is_zero() && d >= Fix128::ZERO {\n        let t = (-b - d.sqrt()) / a.double();\n        if t >= Fix128::ZERO && t <= Fix128::ONE {\n            return Some(TOI { t, point: center_a, normal: Vec3Fix::UNIT_X });\n        }\n    }' \
    --test analytic_sphere_sphere_toi

probe P2_wrapping_discriminant src/ccd.rs \
    random_pairs_of_every_size_meet_exactly_when_they_should \
    $'if let Some(d) = narrow() {' \
    $'if let Some(d) = narrow().or(Some(b * b - Fix128::from_int(4) * a * c)) {' \
    --test analytic_sphere_sphere_toi

probe P3_box_without_radii src/ccd.rs \
    a_hit_on_the_edge_of_the_swept_boxes_is_kept \
    $'let reach = (quarter(radius[0]) + quarter(radius[1])).unsigned_abs() + SLACK;' \
    $'let reach = SLACK;' \
    --test analytic_sphere_sphere_toi

probe P4_box_without_the_other_movement src/ccd.rs \
    a_hit_on_the_edge_of_the_swept_boxes_is_kept \
    $'(quarter(axis(movement[1])) - quarter(axis(movement[0])))' \
    $'quarter(axis(movement[1]))' \
    --test analytic_sphere_sphere_toi

probe P5_box_movement_sign src/ccd.rs \
    a_hit_on_the_edge_of_the_swept_boxes_is_kept \
    $'let end = start + (' \
    $'let end = start - (' \
    --test analytic_sphere_sphere_toi

probe P6_box_passed_through src/ccd.rs \
    random_pairs_of_every_size_meet_exactly_when_they_should \
    $'(start.is_negative() == end.is_negative())' \
    $'true' \
    --test analytic_sphere_sphere_toi

probe P7_path_difference_sign src/ccd.rs \
    head_on_at_any_speed_hits_at_the_closed_form_time \
    $'movement[1].checked_sub(movement[0])' \
    $'movement[0].checked_sub(movement[1])' \
    --test analytic_sphere_sphere_toi

probe P8_wide_path_difference_sign src/ccd.rs \
    head_on_at_any_speed_hits_at_the_closed_form_time \
    $'if p_negative == v_negative {' \
    $'if p_negative != v_negative {' \
    --test analytic_sphere_sphere_toi

probe P9_terms_exchanged src/ccd.rs \
    head_on_at_any_speed_hits_at_the_closed_form_time \
    $'if b_sq < four_ac {' \
    $'if b_sq > four_ac {' \
    --test analytic_sphere_sphere_toi

probe P10_term_not_rounded src/ccd.rs \
    ccd::tests::discriminant_is_the_difference_of_terms_past_the_range \
    $'if dropped > TIE || (dropped == TIE && out.0[0] & 1 == 1) {' \
    $'if dropped > u64::MAX - 1 {' \
    --lib

probe P11_silent_no_hit src/ccd.rs \
    head_on_at_any_speed_hits_at_the_closed_form_time \
    $'Err(TooLarge) => (first_touch_wide(position, movement, radius)?, false),' \
    $'Err(TooLarge) => return None,' \
    --test analytic_sphere_sphere_toi

probe P12_wide_touch_at_the_start src/ccd.rs \
    overlap_at_the_start_is_judged_by_distance_at_any_size \
    $'if dist_sq <= r_sq {' \
    $'if dist_sq < r_sq {' \
    --test analytic_sphere_sphere_toi

probe P13_wide_miss_taken src/ccd.rs \
    head_on_at_any_speed_hits_at_the_closed_form_time \
    $'if closing_sq < ac {' \
    $'if closing_sq > ac {' \
    --test analytic_sphere_sphere_toi

probe P14_wide_touch_at_the_end src/ccd.rs \
    a_hit_on_the_edge_of_the_swept_boxes_is_kept \
    $'if numerator >= a {' \
    $'if numerator > a {' \
    --test analytic_sphere_sphere_toi

probe P15_normal_from_a_wrapping_length src/ccd.rs \
    a_grazing_path_touches_and_one_unit_farther_out_misses \
    $'.try_normalize_scaled()' \
    $'.try_normalize()' \
    --test analytic_sphere_sphere_toi

probe P16_offset_past_the_range src/ccd.rs \
    centres_farther_apart_than_the_range_are_judged_exactly \
    $'.unwrap_or_else(|| half_of(pos_b) - half_of(pos_a))' \
    $'.unwrap_or(pos_b - pos_a)' \
    --test analytic_sphere_sphere_toi

probe P17_box_sides src/ccd.rs \
    ccd::tests::swept_boxes_are_apart_until_radius_and_both_movements_reach \
    $'start.unsigned_abs().min(end.unsigned_abs()) > reach' \
    $'start.unsigned_abs() > reach' \
    --lib

probe P18_wrap_where_the_discriminant_does_not_fit src/ccd.rs \
    a_small_sphere_does_not_cross_a_large_moving_one_unseen \
    $'    let discriminant = discriminant(a, b, c)?;' \
    $'    let discriminant =\n        discriminant(a, b, c).unwrap_or(b * b - Fix128::from_int(4) * a * c);' \
    --test analytic_sphere_sphere_toi

echo "probes: $count"
[ "$count" = 18 ] || fail=1
exit "$fail"
