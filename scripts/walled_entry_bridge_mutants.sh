#!/usr/bin/env bash
# The checks of the bridged step entries (feature gpu-solver-bridge; the
# other entries are in scripts/walled_entry_mutants.sh), each probe through
# scripts/mutant_probe.py (exact test name, base run first):
#
#   E22  PhysicsWorld::substep_with_bridge's read-time walled-field check
#        dropped (its refusal is filtered out); the public test lowers the
#        field's clearance after construction.
#   E28  PhysicsWorld::step_with_bridge's step-start check dropped (every
#        refusal read as a step that runs); the test configures a TGS world
#        with a step rule fixed to TGS's own width, which this path refuses.
#
# Prints one line per probe:
#
#   MUT|<name>|<test>|exit=<code>|<KILLED|SURVIVED|UNVIABLE|NOTHING|BAD_MUTATION|BASE_FAILED|NOT_RESTORED>
#
# and exits 0 only when every probe is KILLED and 2 lines were printed. Run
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
    $'        if let Some(e) = self.walled_shape_refusal(dt, dt) {' \
    $'        if let Some(e) = self.walled_shape_refusal(dt, dt).filter(|_| false) {' \
    --features gpu-solver-bridge --test analytic_walled_step_refusal

probe E28_step_with_bridge src/solver.rs a_tgs_configured_world_on_the_bridge_checks_the_width_it_hands_out \
    $'        if !self.check_step(dt, h, h)? {' \
    $'        if !self.check_step(dt, h, h).or(Ok(true))? {' \
    --features gpu-solver-bridge --test analytic_world_participant_wiring

if [ "$count" != 2 ]; then
    echo "MUT-COUNT|$count of 2"
    fail=1
fi
exit "$fail"
