#!/usr/bin/env bash
# Mutations for three oracles, each run through scripts/mutant_probe.py against
# the test it must turn red (exact name, base run first):
# - the C world queries refuse a faulted world (src/ffi.rs faulted_status);
# - the 27-point box law has one source (src/sdf_collider.rs
#   collide_aabb_checked), read by both the public collide_aabb_sdf and
#   the world's body collider: one mutation of it turns the direct test and the
#   world test red;
# - the particle fluid's SDF step refuses a field without clearance
#   (src/fluid.rs step_with_sdf).
# Prints one line per probe:
#
#   MUT|<name>|<test>|exit=<code>|<KILLED|SURVIVED|UNVIABLE|NOTHING|BAD_MUTATION|BASE_FAILED|NOT_RESTORED>
#
# and exits 0 only when every probe is KILLED and 4 lines were printed. Run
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
CORE_FROM=$'        (max.y - min.y).half(),\n        (max.z - min.z).half(),\n    );\n    collide_points_checked('
CORE_TO=$'        max.y - min.y,\n        (max.z - min.z).half(),\n    );\n    collide_points_checked('
probe A1_core_direct src/sdf_collider.rs sdf_collider::tests::test_aabb_vs_ground \
    "$CORE_FROM" "$CORE_TO" --lib
probe A1_core_world src/sdf_collider.rs a_box_lands_flat_on_a_ball_by_its_face_centre \
    "$CORE_FROM" "$CORE_TO" --test analytic_sdf_body_collider

# the particle fluid's SDF step reads no reach refusal
FLUID_FROM=$'colliders_reach_refusal(sdf_colliders, 0.0) {\n            return Err(FluidSdfStepRefusal::Collider(refusal));'
FLUID_TO=$'colliders_reach_refusal(sdf_colliders, 0.0).filter(|_| false) {\n            return Err(FluidSdfStepRefusal::Collider(refusal));'
probe R1_fluid_refusal src/fluid.rs fluid_step_with_sdf_refuses_a_field_without_clearance \
    "$FLUID_FROM" "$FLUID_TO" --test analytic_walled_step_refusal

if [ "$count" != 4 ]; then
    echo "MUT-COUNT|$count of 4"
    fail=1
fi
exit "$fail"
