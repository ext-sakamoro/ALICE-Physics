#!/usr/bin/env bash
# Mutation of the continuous-collision sweep's rigid cast
# (PhysicsWorld::cast_sphere_rigid in src/world_shape_query.rs): the cast reads
# no SDF collider whatever its filter says, which is why it has no refusal to
# return. The probe lets the filter's SDF colliders through to the swept-sphere
# core and runs the unit test that puts a walled SDF collider in front of a
# body, through scripts/mutant_probe.py (exact test name, base run first).
# Prints one line:
#
#   MUT|<name>|<test>|exit=<code>|<KILLED|SURVIVED|UNVIABLE|NOTHING|BAD_MUTATION|BASE_FAILED|NOT_RESTORED>
#
# and exits 0 only when the probe is KILLED and 1 line was printed. Run from
# the repository root:
#
#   bash scripts/rigid_cast_mutants.sh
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
        -- --locked --profile ci-test --lib "$test" -- --exact > "/tmp/mut-$name.log" 2>&1
    local rc=$?
    echo "MUT|$name|$test|exit=$rc|$(verdict "$rc")"
    count=$((count + 1))
    [ "$rc" = 0 ] || fail=1
}

probe R1_sdf_admitted src/world_shape_query.rs \
    world_shape_query::tests::rigid_cast::the_rigid_cast_passes_the_sdf_collider_and_hits_the_body \
    '        let filter = filter.with_sdf(false);' \
    '        let filter = *filter;'

if [ "$count" != 1 ]; then
    echo "MUT-COUNT|$count of 1"
    fail=1
fi
exit "$fail"
