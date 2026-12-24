#!/usr/bin/env bash
# One mutation of the friction between the particle fluid and its solids (src/fluid.rs), each
# run through scripts/mutant_probe.py against the test of src/fluid.rs (friction_tests) it
# must turn red (filter = the exact test name, with a base run first). Prints one line per
# mutation, `MUT|<name>|<test>|exit=<code>|<verdict>|<probe line>`, and exits 0 only when every
# one is KILLED. Run from the repository root on a clean tree:
#
#   bash scripts/fluid_friction_mutants.sh
#
# Author: Moroya Sakamoto
set -u
cd "$(dirname "$0")/.." || exit 9
if [ -n "$(git status --porcelain -- src/fluid.rs src/fluid_boundary_map.rs)" ]; then
    echo "refusing: a file this script mutates or runs has uncommitted changes" >&2
    exit 9
fi

verdict() {
    case "$1" in
        0) echo KILLED ;; 2) echo SURVIVED ;; 3) echo UNVIABLE ;; 4) echo NOTHING ;;
        5) echo BAD_MUTATION ;; 6) echo BASE_FAILED ;; 7) echo NOT_RESTORED ;; 8) echo KILLED_BY_OTHER_PANIC ;; *) echo "EXIT_$1" ;;
    esac
}
fail=0
probe() { # name file test from to [the oracle's own panic text, which the kill must carry]
    local expect=()
    [ -n "${6:-}" ] && expect=(--expect "$6")
    python3 scripts/mutant_probe.py --file "$2" --from "$4" --to "$5" --base ${expect[@]+"${expect[@]}"} \
        -- --locked --profile ci-test --lib "fluid::friction_tests::$3" -- --exact > "/tmp/mut-$1.log" 2>&1
    local rc=$?
    echo "MUT|$1|fluid::friction_tests::$3|exit=$rc|$(verdict "$rc")|$(cat "/tmp/mut-$1.log")"
    [ "$rc" = 0 ] || fail=1
}
F=src/fluid.rs
probe E1_mass_return_removed "$F" a_point_without_mass_is_held_but_not_rubbed '        if m.is_zero() {
            return false;
        }
        let n_bodies' '        let n_bodies'
exit "$fail"
