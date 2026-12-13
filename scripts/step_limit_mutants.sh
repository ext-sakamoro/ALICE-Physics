#!/usr/bin/env bash
# Mutations of the step-limit checks of the SDF marches (src/sdf_ccd.rs reads
# a walled field's step_limit at every step and refuses an answer that is not
# positive or not a number, src/sdf_collider.rs step_limit_refusal): each
# probe drops or loosens one check and runs the public test that pins it
# (tests/analytic_step_limit_refusal.rs), through scripts/mutant_probe.py
# (exact test name, base run first, release profile as the checks must hold
# without debug assertions). Prints one line per probe:
#
#   MUT|<name>|<test>|exit=<code>|<KILLED|SURVIVED|UNVIABLE|NOTHING|BAD_MUTATION|BASE_FAILED|NOT_RESTORED>
#
# and exits 0 only when every probe is KILLED and 5 lines were printed. Run
# from the repository root:
#
#   bash scripts/step_limit_mutants.sh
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
probe() { # name file test from to
    local name=$1 file=$2 test=$3 from=$4 to=$5
    python3 scripts/mutant_probe.py --file "$file" --from "$from" --to "$to" --base \
        -- --locked --release --test analytic_step_limit_refusal "$test" -- --exact \
        > "/tmp/mut-$name.log" 2>&1
    local rc=$?
    echo "MUT|$name|$test|exit=$rc|$(verdict "$rc")"
    count=$((count + 1))
    [ "$rc" = 0 ] || fail=1
}

TRACE=$'            let local = field.query_step_limit(lx, ly, lz, ldir.0, ldir.1, ldir.2);\n            if let Some(refusal) = crate::sdf_collider::step_limit_refusal(local) {'
MARCH=$'            let local = sdf.field.step_limit(lx, ly, lz, ldir.0, ldir.1, ldir.2);\n            if let Some(refusal) = crate::sdf_collider::step_limit_refusal(local) {'
probe S1_trace_check src/sdf_ccd.rs a_sphere_trace_refuses_a_step_limit_that_cannot_bound_a_step \
    "$TRACE" "${TRACE/step_limit_refusal(local)/step_limit_refusal(local).filter(|_| false)}"
probe S2_march_check src/sdf_ccd.rs a_ray_march_refuses_a_step_limit_that_cannot_bound_a_step \
    "$MARCH" "${MARCH/step_limit_refusal(local)/step_limit_refusal(local).filter(|_| false)}"
probe S3_world_ray src/sdf_ccd.rs the_world_ray_queries_refuse_a_step_limit_named_by_collider \
    "$MARCH" "${MARCH/step_limit_refusal(local)/step_limit_refusal(local).filter(|_| false)}"
probe S4_zero_edge src/sdf_collider.rs a_sphere_trace_refuses_a_step_limit_that_cannot_bound_a_step \
    '    (limit.is_nan() || limit <= 0.0).then_some' '    (limit.is_nan() || limit < 0.0).then_some'
probe S5_nan src/sdf_collider.rs a_ray_march_refuses_a_step_limit_that_cannot_bound_a_step \
    '    (limit.is_nan() || limit <= 0.0).then_some' '    (limit <= 0.0).then_some'

if [ "$count" != 5 ]; then
    echo "MUT-COUNT|$count of 5"
    fail=1
fi
exit "$fail"
