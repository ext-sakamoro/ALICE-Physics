#!/usr/bin/env bash
# Mutations of the bindings' water cap (src/binding_api.rs add_water_block) and of the
# boundary count it reads (src/fluid.rs Fluid::box_boundary_count), each run through
# scripts/mutant_probe.py against the test it must turn red (exact test name, base run
# first). One line per mutation:
#
#   MUT|<name>|<test>|exit=<code>|<KILLED|SURVIVED|...>|<probe line>
#
# Exits 0 only when every mutation is KILLED. Run from the repository root on a clean tree:
#
#   bash scripts/water_cap_mutants.sh
#
# Author: Moroya Sakamoto
set -u
cd "$(dirname "$0")/.." || exit 9
if [ -n "$(git status --porcelain -- src/binding_api.rs src/fluid.rs tests/analytic_fluid_box_boundary.rs)" ]; then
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
lib() { # name file test from to
    python3 scripts/mutant_probe.py --file "$2" --from "$4" --to "$5" --base \
        -- --locked --profile ci-test --lib "binding_api::tests::$3" -- --exact > "/tmp/mut-wc-$1.log" 2>&1
    local rc=$?
    echo "MUT|$1|binding_api::tests::$3|exit=$rc|$(verdict "$rc")|$(cat "/tmp/mut-wc-$1.log")"
    [ "$rc" = 0 ] || fail=1
}
lib_bounded() { # name file test from to (stopped after 900 s: exit 9 is a kill)
    python3 scripts/mutant_probe.py --timeout 900 --file "$2" --from "$4" --to "$5" --base \
        -- --locked --profile ci-test --lib "binding_api::tests::$3" -- --exact > "/tmp/mut-wc-$1.log" 2>&1
    local rc=$?
    local v; v=$(verdict "$rc")
    [ "$rc" = 9 ] && { v=KILLED_BY_TIME_BOUND; rc=0; }
    echo "MUT|$1|binding_api::tests::$3|exit=$rc|$v|$(cat "/tmp/mut-wc-$1.log")"
    [ "$rc" = 0 ] || fail=1
}
integ() { # name file test from to
    python3 scripts/mutant_probe.py --file "$2" --from "$4" --to "$5" --base \
        -- --locked --profile ci-test --test analytic_fluid_box_boundary "$3" -- --exact > "/tmp/mut-wc-$1.log" 2>&1
    local rc=$?
    echo "MUT|$1|analytic_fluid_box_boundary::$3|exit=$rc|$(verdict "$rc")|$(cat "/tmp/mut-wc-$1.log")"
    [ "$rc" = 0 ] || fail=1
}
B=src/binding_api.rs
F=src/fluid.rs
# the cap counts the water only (the tank is not limited)
lib C1_tank_not_capped "$B" a_water_block_at_the_total_cap_is_added_and_one_past_it_is_refused \
    '2, WATER_MAX_PARTICLES - n)?;' '2, usize::MAX)?;'
# the per-side stops: without them a side of 2^40 m at 0.01 m is counted one step per cell
# (1e14 steps), so the test does not end; killed by the time bound. 900 s covers the
# mutated tree's build (the lib test build of this profile) and the test's own 0.1 s many
# times over; a run that ends within it is read as usual
lib_bounded C2_tank_side_not_stopped "$F" a_tank_far_past_the_cap_is_refused_before_it_is_laid \
    '        let side = i64::try_from(limit).unwrap_or(i64::MAX);' '        let side = i64::MAX;'
lib_bounded C7_block_side_not_stopped "$B" a_tank_far_past_the_cap_is_refused_before_it_is_laid \
    '        Fluid::lattice_cells_up_to(lo, hi, s, cap).and_then(|c| usize::try_from(c).ok())' \
    '        Fluid::lattice_cells_up_to(lo, hi, s, i64::MAX).and_then(|c| usize::try_from(c).ok())'
# a block outside its tank is let through (the outside check is gone)
lib C3_outside_not_refused "$B" a_water_block_outside_its_tank_is_refused \
    '    if !inside(a.tank_min, a.min) || !inside(a.max, a.tank_max) || !inside(a.min, a.max) {' \
    '    if !inside(a.min, a.max) {'
# the closed form is off by one
integ C4_count_off_by_one "$F" the_boundary_count_is_the_closed_form_of_the_laying \
    '        let count = outer - nx * ny * nz;' '        let count = outer - nx * ny * nz + 1;'
# the count's limit is not applied
integ C5_limit_ignored "$F" the_boundary_count_is_the_closed_form_of_the_laying \
    '        (count <= limit).then_some(count)' '        Some(count)'
# the walls of the closed form count one layer up instead of none (`ny + l` -> `ny + 2l`)
integ C6_wrong_height "$F" the_boundary_count_is_the_closed_form_of_the_laying \
    '            .checked_mul(ny.checked_add(l)?)?' '            .checked_mul(ny.checked_add(l * 2)?)?'
exit $fail
