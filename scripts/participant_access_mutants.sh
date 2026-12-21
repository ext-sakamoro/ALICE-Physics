#!/usr/bin/env bash
# Mutations of the scoped participant access and the shared registration path
# (src/solver/participants.rs) and of the typed holder's downcast (src/world_participant.rs), each run through scripts/mutant_probe.py against the
# test it must turn red (exact test name, base run first). One line per mutation:
#
#   MUT|<name>|<test>|exit=<code>|<KILLED|SURVIVED|...>|<probe line>
#
# Exits 0 only when every mutation is KILLED. Run from the repository root on a clean tree:
#
#   bash scripts/participant_access_mutants.sh
#
# Author: Moroya Sakamoto
set -u
cd "$(dirname "$0")/.." || exit 9
if [ -n "$(git status --porcelain -- src/solver/participants.rs src/world_participant.rs tests/participant_access.rs)" ]; then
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
probe() { # name file test from to
    python3 scripts/mutant_probe.py --file "$2" --from "$4" --to "$5" --base \
        -- --locked --profile ci-test --test participant_access "$3" -- --exact > "/tmp/mut-pa-$1.log" 2>&1
    local rc=$?
    echo "MUT|$1|participant_access::$3|exit=$rc|$(verdict "$rc")|$(cat "/tmp/mut-pa-$1.log")"
    [ "$rc" = 0 ] || fail=1
}
P=src/solver/participants.rs
W=src/world_participant.rs
# the typed holder does not offer its participant: coupling after registration cannot reach it
probe A1_typed_not_reachable "$W" coupling_after_registration_changes_the_digest_and_the_water_pushes_the_body \
    '        Some(&mut self.0)' '        None'
# the invariant check after the closure is gone
probe A2_no_recheck "$P" a_participant_that_changes_its_ports_faults_the_world_and_later_access_is_refused \
    '        let moved = p.participant().kind() != kind || after != before;' '        let moved = false && (p.participant().kind() != kind || after != before);'
# the index is off by one
probe A3_index_off_by_one "$P" an_index_past_the_last_participant_is_out_of_range \
    '            .get_mut(index)' '            .get_mut(index.saturating_sub(1))'
# a recorded fault does not refuse the access
probe A4_fault_not_checked "$P" a_participant_that_changes_its_ports_faults_the_world_and_later_access_is_refused \
    '        if self.fault().is_some() {
            return Err(ParticipantAccessError::Faulted);' '        if false {
            return Err(ParticipantAccessError::Faulted);'
# the shared registration path drops a check: the typed registration must still refuse
probe A5_zero_steps_not_refused "$P" the_typed_registration_refuses_what_the_boxed_one_refuses \
    '            if steps == 0 {' '            if false {'
probe A6_zero_fixed_step_not_refused "$P" the_typed_registration_refuses_what_the_boxed_one_refuses \
    '            if step <= Fix128::ZERO {' '            if false {'
probe A7_steps_above_substeps_not_refused "$P" the_typed_registration_refuses_what_the_boxed_one_refuses \
    '            if steps as usize > self.config.substeps {
                return Err(RegisterError::StepsPerFrameAboveSubsteps {' '            if false {
                return Err(RegisterError::StepsPerFrameAboveSubsteps {'
# a registration goes in front instead of last: the shared order is lost
probe A8_typed_registers_last_first "$P" boxed_and_typed_registrations_share_one_order \
    '        list.push(stored);' '        list.insert(0, stored);'
# the check compares the ports only (step rule and semantics identifier not read)
probe A9_ports_only "$P" a_change_of_step_rule_semantics_or_kind_faults_the_world \
    '        let seen = |p: &dyn Participant| (p.step_rule(), p.ports().to_vec(), p.semantics_id());' \
    '        let seen = |p: &dyn Participant| p.ports().to_vec();'
# the kind is not compared
probe A10_kind_not_compared "$P" a_change_of_step_rule_semantics_or_kind_faults_the_world \
    '        let moved = p.participant().kind() != kind || after != before;' '        let moved = after != before;'
# a closure that unwinds leaves the world unfaulted (the guard never armed)
probe A11_guard_unarmed "$P" a_panicking_closure_faults_the_world \
    '            armed: true,' '            armed: false,'
# the guard stays armed after a closure that returns
probe A12_guard_left_armed "$P" a_panicking_closure_faults_the_world \
    '        guard.armed = false;' '        guard.armed = true;'
exit $fail
