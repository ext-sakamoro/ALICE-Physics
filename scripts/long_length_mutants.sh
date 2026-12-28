#!/usr/bin/env bash
# Mutations of the lengths beyond the square range: the idle rule of the sleep
# with a length that wraps, for either speed, and a length out of range read
# as idle (S1-S4); the far form of the n-body pair: never taken, taken too
# late, one distance left out, the scale of the lengths not given back, the
# softening left out or not scaled, the light mass multiplied first, the
# masses exchanged, a wrong sign, no potential, a product that wraps, a
# second product that wraps, a pull out of range read as nothing, the light
# mass not tried first, an energy that wraps (N1-N15). Each runs through scripts/mutant_probe.py (exact test name, base
# run first) and prints
#
#   MUT|<name>|<test>|exit=<code>|<KILLED|SURVIVED|UNVIABLE|NOTHING|BAD_MUTATION|BASE_FAILED|NOT_RESTORED>
#
# and the script exits 0 only when every probe is KILLED and 19 lines were
# printed. Run from the repository root:
#
#   bash scripts/long_length_mutants.sh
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

probe S1_wrapping_length src/sleeping.rs \
    a_body_too_fast_to_square_its_speed_stays_awake \
    $'v.checked_length_scaled().is_some_and(|s| s < limit)' \
    $'v.length() < limit' \
    --test analytic_sleep_by_time

probe S2_no_length_is_idle src/sleeping.rs \
    no_speed_above_the_threshold_counts_as_idle \
    $'v.checked_length_scaled().is_some_and(|s| s < limit)' \
    $'v.checked_length_scaled().is_none_or(|s| s < limit)' \
    --test analytic_sleep_by_time

probe S3_angular_wraps src/sleeping.rs \
    no_speed_above_the_threshold_counts_as_idle \
    $'below(body.angular_velocity, self.config.angular_threshold)' \
    $'body.angular_velocity.length() < self.config.angular_threshold' \
    --test analytic_sleep_by_time

probe S4_linear_wraps src/sleeping.rs \
    no_speed_above_the_threshold_counts_as_idle \
    $'below(body.velocity, self.config.linear_threshold)' \
    $'body.velocity.length() < self.config.linear_threshold' \
    --test analytic_sleep_by_time

probe N1_switch_off src/nbody.rs \
    a_far_pair_attracts_with_the_inverse_square \
    $'if s.is_some_and(|s| s < NEAR_LIMIT) {' \
    $'if s.is_some_and(|s| s < Fix128::ZERO) {' \
    --test analytic_nbody_participant

probe N2_switch_late src/nbody.rs \
    a_far_pair_attracts_with_the_inverse_square \
    $'if s.is_some_and(|s| s < NEAR_LIMIT) {' \
    $'if s.is_some_and(|s| s < Fix128::from_raw(0, 1 << 20)) {' \
    --test analytic_nbody_participant

probe N3_one_distance_left_out src/nbody.rs \
    a_far_pair_attracts_with_the_inverse_square \
    $'(far.direction.checked_scale(far.over_rho(over)?)?, over)' \
    $'(far.direction.checked_scale(over)?, over)' \
    --test analytic_nbody_participant

probe N4_scale_not_given_back src/nbody.rs \
    a_far_pair_attracts_with_the_inverse_square \
    $'Some(q) => Some(q / LENGTH_SCALE),' \
    $'Some(q) => Some(q),' \
    --test analytic_nbody_participant

probe N5_softening_left_out_scaled src/nbody.rs \
    a_far_pair_attracts_with_the_inverse_square \
    $'(d.length_squared() + eps * eps).sqrt()' \
    $'d.length_squared().sqrt()' \
    --test analytic_nbody_participant

probe N6_softening_not_scaled src/nbody.rs \
    a_far_pair_attracts_with_the_inverse_square \
    $'(d / LENGTH_SCALE, eps / LENGTH_SCALE)' \
    $'(d / LENGTH_SCALE, eps)' \
    --test analytic_nbody_participant

probe N7_light_mass_first src/nbody.rs \
    a_small_constant_keeps_its_digits_with_a_heavy_and_a_light_body \
    $'            .checked_mul(large)?\n            .checked_mul(small)' \
    $'            .checked_mul(small)?\n            .checked_mul(large)' \
    --test analytic_nbody_participant

probe N8_masses_exchanged src/nbody.rs \
    acceleration_and_potential_hold_at_any_distance \
    $'(far.pull(g, masses[j]), far.pull(g, masses[i]))' \
    $'(far.pull(g, masses[i]), far.pull(g, masses[j]))' \
    --test analytic_nbody

probe N9_wrong_sign src/nbody.rs \
    acceleration_and_potential_hold_at_any_distance \
    $'out[j] = out[j] - on_j;' \
    $'out[j] = out[j] + on_j;' \
    --test analytic_nbody

probe N10_far_potential_left_out src/nbody.rs \
    acceleration_and_potential_hold_at_any_distance \
    $'Some(strength) => far.product_over_rho(strength, small),' \
    $'Some(strength) => far.product_over_rho(strength, Fix128::ZERO),' \
    --test analytic_nbody

probe N11_product_wraps src/nbody.rs \
    acceleration_and_potential_hold_at_any_distance \
    $'match large.checked_mul(small) {' \
    $'match Some(large * small) {' \
    --test analytic_nbody

probe N12_second_product_wraps src/nbody.rs \
    acceleration_and_potential_hold_at_any_distance \
    $'None => self.over_rho(large)?.checked_mul(small),' \
    $'None => Some(self.over_rho(large)? * small),' \
    --test analytic_nbody

probe N13_pull_out_of_range_is_nothing src/nbody.rs \
    a_distant_pair_out_of_range_is_refused_by_name \
    $'None => self.over_rho(a)?.checked_mul(self.over_rho(b)?)?,' \
    $'None => self.over_rho(a)?.checked_mul(self.over_rho(b)?).unwrap_or(Fix128::ZERO),' \
    --test analytic_nbody

probe N14_light_mass_refused src/nbody.rs \
    a_distant_pair_out_of_range_is_refused_by_name \
    $'Some(strength) => far.product_over_rho(strength, large),' \
    $'Some(_) => far.product_over_rho(g, large)?.checked_mul(small),' \
    --test analytic_nbody

probe N15_energy_wraps src/nbody.rs \
    a_distant_pair_out_of_range_is_refused_by_name \
    $'let g = self.gravitational_constant;\n        let (small, large) = if a < b { (a, b) } else { (b, a) };\n        match g.checked_mul(large) {' \
    $'let g = self.gravitational_constant;\n        let (small, large) = if a < b { (a, b) } else { (b, a) };\n        match Some(g * large) {' \
    --test analytic_nbody

echo "probes: $count"
[ "$count" = 19 ] || fail=1
exit "$fail"
