#!/usr/bin/env bash
# Mutations of the Magic Formula tyre's construction checks
# (MagicFormulaTire::try_new, check_mf_axis in src/vehicle_dynamics/tire.rs):
# each probe drops or loosens one check and runs the public test that names
# that class (tests/analytic_magic_formula_tire_params.rs), through
# scripts/mutant_probe.py (exact test name, base run first). Prints one line
# per probe:
#
#   MUT|<name>|<test>|exit=<code>|<KILLED|SURVIVED|UNVIABLE|NOTHING|BAD_MUTATION|BASE_FAILED|NOT_RESTORED>
#
# and exits 0 only when every probe is KILLED and 4 lines were printed. Run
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
probe() { # name test from to
    local name=$1 test=$2 from=$3 to=$4
    python3 scripts/mutant_probe.py --file src/vehicle_dynamics/tire.rs --from "$from" --to "$to" --base \
        -- --locked --profile ci-test --test analytic_magic_formula_tire_params "$test" -- --exact \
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

if [ "$count" != 4 ]; then
    echo "MUT-COUNT|$count of 4"
    fail=1
fi
exit "$fail"
