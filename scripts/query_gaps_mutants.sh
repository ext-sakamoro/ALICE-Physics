#!/usr/bin/env bash
# Mutations for two oracles, each run through scripts/mutant_probe.py against
# the test it must turn red (exact name, base run first):
# - the C world queries refuse a faulted world (src/ffi.rs faulted_status);
# - the 27-point box law has one source (src/sdf_collider.rs
#   collide_aabb_sdf_unchecked), read by both the public collide_aabb_sdf and
#   the world's body collider: one mutation of it turns the direct test and the
#   world test red.
# Prints one line per probe:
#
#   MUT|<name>|<test>|exit=<code>|<KILLED|SURVIVED|UNVIABLE|NOTHING|BAD_MUTATION|BASE_FAILED|NOT_RESTORED>
#
# and exits 0 only when every probe is KILLED and 3 lines were printed. Run
# from the repository root:
#
#   bash scripts/query_gaps_mutants.sh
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
probe() { # name file test from to cargo-args...
    local name=$1 file=$2 test=$3 from=$4 to=$5
    shift 5
    python3 scripts/mutant_probe.py --file "$file" --from "$from" --to "$to" --base \
        -- --locked --profile ci-test "$@" "$test" -- --exact > "/tmp/mut-$name.log" 2>&1
    local rc=$?
    echo "MUT|$name|$test|exit=$rc|$(verdict "$rc")"
    count=$((count + 1))
    [ "$rc" = 0 ] || fail=1
}

# the faulted check reads no fault
probe F1_fault_not_checked src/ffi.rs \
    ffi::tests::every_world_query_refuses_a_faulted_world_and_writes_nothing \
    $'-> Option<i32> {\n    w.fault().map(' $'-> Option<i32> {\n    w.fault().filter(|_| false).map(' \
    --lib --features ffi

# the box core takes the full height as the half height
CORE_FROM=$'        (max.y - min.y).half(),\n        (max.z - min.z).half(),\n    );\n    collide_points_sdf('
CORE_TO=$'        max.y - min.y,\n        (max.z - min.z).half(),\n    );\n    collide_points_sdf('
probe A1_core_direct src/sdf_collider.rs sdf_collider::tests::test_aabb_vs_ground \
    "$CORE_FROM" "$CORE_TO" --lib
probe A1_core_world src/sdf_collider.rs a_box_lands_flat_on_a_ball_by_its_face_centre \
    "$CORE_FROM" "$CORE_TO" --test analytic_sdf_body_collider

if [ "$count" != 3 ]; then
    echo "MUT-COUNT|$count of 3"
    fail=1
fi
exit "$fail"
