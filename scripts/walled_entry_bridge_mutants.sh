#!/usr/bin/env bash
# The read-time walled-field check of the bridged step entry
# (PhysicsWorld::substep_with_bridge, feature gpu-solver-bridge; the other
# entries are in scripts/walled_entry_mutants.sh): the probe drops the check
# (its refusal is filtered out) and runs the public test that lowers the
# field's clearance after construction, through scripts/mutant_probe.py
# (exact test name, base run first). Prints one line:
#
#   MUT|<name>|<test>|exit=<code>|<KILLED|SURVIVED|UNVIABLE|NOTHING|BAD_MUTATION|BASE_FAILED|NOT_RESTORED>
#
# and exits 0 only when every probe is KILLED and 1 line was printed. Run
# from the repository root:
#
#   bash scripts/walled_entry_bridge_mutants.sh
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
    # shellcheck disable=SC2068
    python3 scripts/mutant_probe.py --file "$file" --from "$from" --to "$to" --base \
        -- --locked --profile ci-test $@ "$test" -- --exact > "/tmp/mut-$name.log" 2>&1
    local rc=$?
    echo "MUT|$name|$test|exit=$rc|$(verdict "$rc")"
    count=$((count + 1))
    [ "$rc" = 0 ] || fail=1
}

probe E22_substep_with_bridge src/solver.rs bridged::the_bridged_steps_refuse_a_clearance_lowered_after_the_collider_was_added \
    $'            .map_err(crate::world_participant::StepError::BridgeMismatch)?;\n        if let Some(f) = self.fault() {\n            return Err(crate::world_participant::StepError::Faulted(f));\n        }\n        if let Some(e) = self.walled_shape_refusal() {' \
    $'            .map_err(crate::world_participant::StepError::BridgeMismatch)?;\n        if let Some(f) = self.fault() {\n            return Err(crate::world_participant::StepError::Faulted(f));\n        }\n        if let Some(e) = self.walled_shape_refusal().filter(|_| false) {' \
    --features gpu-solver-bridge --test analytic_walled_step_refusal

if [ "$count" != 1 ]; then
    echo "MUT-COUNT|$count of 1"
    fail=1
fi
exit "$fail"
