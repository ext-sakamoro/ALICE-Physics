#!/usr/bin/env bash
# Mutations of the tyre models' construction checks
# (MagicFormulaTire::try_new, check_mf_axis, BrushTire::try_new in
# src/vehicle_dynamics/tire.rs): each probe drops or loosens one check and
# runs the public test that names that class
# (tests/analytic_magic_formula_tire_params.rs,
# tests/analytic_brush_tire_params.rs), through
# scripts/mutant_probe.py (exact test name, base run first). Prints one line
# per probe:
#
#   MUT|<name>|<test>|exit=<code>|<KILLED|SURVIVED|UNVIABLE|NOTHING|BAD_MUTATION|BASE_FAILED|NOT_RESTORED>
#
# and exits 0 only when every probe is KILLED and 6 lines were printed. Run
# from the repository root:
#
#   bash scripts/tire_param_mutants.sh
#
# Author: Moroya Sakamoto
set -u
cd "$(dirname "$0")/.." || exit 9

verdict() {
    case "$1" in
        0) echo KILLED ;; 2) echo SURVIVED ;; 3) echo UNVIABLE ;; 4) echo NOTHING ;;
        5) echo BAD_MUTATION ;; 6) echo BASE_FAILED ;; 7) echo NOT_RESTORED ;; *) echo "EXIT_$1" ;;
    esac
}
fail=0
count=0
probe() { # name test from to [test file]
    local name=$1 test=$2 from=$3 to=$4 file=${5:-analytic_magic_formula_tire_params}
    python3 scripts/mutant_probe.py --file src/vehicle_dynamics/tire.rs --from "$from" --to "$to" --base \
        -- --locked --profile ci-test --test "$file" "$test" -- --exact \
        > "/tmp/mut-$name.log" 2>&1
    local rc=$?
    echo "MUT|$name|$test|exit=$rc|$(verdict "$rc")"
    count=$((count + 1))
    [ "$rc" = 0 ] || fail=1
}

T=each_coefficient_outside_the_condition_is_refused_by_name
probe T1_drop_b "$T" '    if b <= Fix128::ZERO {' '    if false && b <= Fix128::ZERO {'
probe T2_drop_c "$T" '    if c <= Fix128::ZERO || c > Fix128::from_int(2) {' '    if false {'
probe T3_drop_e "$T" '    if e > Fix128::ONE {' '    if false && e > Fix128::ONE {'
probe T4_c_edge the_edges_of_the_condition_are_accepted \
    '    if c <= Fix128::ZERO || c > Fix128::from_int(2) {' \
    '    if c <= Fix128::ZERO || c >= Fix128::from_int(2) {'
probe T5_brush_drop a_stiffness_that_is_not_positive_is_refused_by_axis_and_value \
    '            if stiffness <= Fix128::ZERO {' \
    '            if false && stiffness <= Fix128::ZERO {' \
    analytic_brush_tire_params
probe T6_brush_zero_edge a_stiffness_that_is_not_positive_is_refused_by_axis_and_value \
    '            if stiffness <= Fix128::ZERO {' \
    '            if stiffness < Fix128::ZERO {' \
    analytic_brush_tire_params

if [ "$count" != 6 ]; then
    echo "MUT-COUNT|$count of 6"
    fail=1
fi
exit "$fail"
