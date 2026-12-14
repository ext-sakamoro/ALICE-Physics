#!/usr/bin/env bash
# One mutation per oracle of tests/step_entries_refusal.rs, each run through
# scripts/mutant_probe.py against the oracle it must turn red (filter = the exact
# test name, with a base run first): each stepping entry skips its check before
# its first write, drops the step's result, reports a fault as not written, or
# advances its frame before the step. Prints one line per mutation:
#
#   MUT|<name>|<test>|exit=<code>|<KILLED|SURVIVED|UNVIABLE|NOTHING|BAD_MUTATION|BASE_FAILED|NOT_RESTORED>
#
# and exits 0 only when every mutation is KILLED and 14 lines were printed. Run
# from the repository root:
#
#   bash scripts/step_entries_mutants.sh
#
# Author: Moroya Sakamoto
set -u
cd "$(dirname "$0")/.." || exit 9

T=step_entries_refusal
verdict() {
    case "$1" in
        0) echo KILLED ;; 2) echo SURVIVED ;; 3) echo UNVIABLE ;; 4) echo NOTHING ;;
        5) echo BAD_MUTATION ;; 6) echo BASE_FAILED ;; 7) echo NOT_RESTORED ;; *) echo "EXIT_$1" ;;
    esac
}
fail=0
count=0
probe() { # name file test from to
    python3 scripts/mutant_probe.py --file "$2" --from "$4" --to "$5" --base \
        -- --locked --profile ci-test --test "$T" "$3" -- --exact > "/tmp/mut-$1.log" 2>&1
    local rc=$?
    echo "MUT|$1|$3|exit=$rc|$(verdict "$rc")"
    count=$((count + 1))
    [ "$rc" = 0 ] || fail=1
}

S=src/vehicle_dynamics/scenario.rs
CHECK='self.world.check_step_refusal(self.dt)?;'

# each entry skips its check before its first write
probe S1_replay_skips_check src/input_log.rs a_replay_refused_before_its_first_step_writes_nothing \
    '.check_step_refusal(dt)' '.check_step_refusal(dt - dt)'
probe S2_nbody_skips_check src/nbody.rs an_n_body_step_refused_before_its_half_kick_writes_nothing \
    'world.check_step_refusal(dt)?;' ''
probe S3_frame_skips_check src/netcode.rs a_frame_refused_before_its_inputs_writes_nothing_and_keeps_the_frame \
    "$CHECK" ''
# the scenario entries read the world's check (and the road's) through
# check_refusals(): one mutant per call site, one inside it
probe S4_scenario_step_skips_check "$S" scenario_frames_refused_before_the_update_write_nothing \
    $'            return Ok(());\n        }\n        self.check_refusals()?;\n        self.advance(' \
    $'            return Ok(());\n        }\n        self.advance('
probe S5_step_with_skips_check "$S" scenario_frames_refused_before_the_update_write_nothing \
    $'for _ in 0..frames {\n            self.check_refusals()?;' 'for _ in 0..frames {'
probe S6_run_tracks_skips_check "$S" scenario_frames_refused_before_the_update_write_nothing \
    $'for k in 0..frames {\n            self.check_refusals()?;' 'for k in 0..frames {'
probe S7_refusals_skip_world_check "$S" scenario_frames_refused_before_the_update_write_nothing \
    $'    fn check_refusals(&self) -> Result<(), crate::world_participant::StepError> {\n        '"$CHECK" \
    $'    fn check_refusals(&self) -> Result<(), crate::world_participant::StepError> {'

# each entry drops the step's result
probe D1_replay_drops_result src/input_log.rs a_replay_whose_step_faults_reports_the_write_and_stops \
    $'.step(dt)\n                .map_err(|error| ReplayError::Step { step, error })?;' '.step(dt).ok();'
probe D2_nbody_drops_result src/nbody.rs an_n_body_step_that_faults_reports_the_write \
    'world.step(dt)?;' 'world.step(dt).ok();'
probe D3_frame_drops_result src/netcode.rs a_frame_whose_step_faults_keeps_the_frame_and_the_history \
    'self.world.step(self.dt)?;' 'self.world.step(self.dt).ok();'
probe D4_scenario_drops_result "$S" a_scenario_frame_whose_step_faults_keeps_frame_time_and_recording \
    'self.world.step(self.dt)?;' 'self.world.step(self.dt).ok();'

# a fault is reported as not written
probe W1_fault_not_written src/world_participant.rs an_n_body_step_that_faults_reports_the_write \
    'Self::FaultRaised(_) => true,' 'Self::FaultRaised(_) => false,'

# the frame advances before the step
probe O1_frame_before_step src/netcode.rs a_frame_whose_step_faults_keeps_the_frame_and_the_history \
    $'        self.world.step(self.dt)?;\n        self.frame += 1;' \
    $'        self.frame += 1;\n        self.world.step(self.dt)?;'
probe O2_frame_before_step_applicator src/netcode.rs \
    a_refusal_the_applicator_causes_keeps_the_frame_and_leaves_its_write_to_the_caller \
    $'        self.world.step(self.dt)?;\n        self.frame += 1;' \
    $'        self.frame += 1;\n        self.world.step(self.dt)?;'

if [ "$count" != 14 ]; then
    echo "MUT-COUNT|$count of 14"
    fail=1
fi
exit "$fail"
