#!/usr/bin/env bash
# The wall checks of a fluid's solids (src/fluid.rs, src/fluid_participant.rs),
# each probe through scripts/mutant_probe.py (exact test name, base run first)
# against tests/analytic_fluid_solid_refusal.rs:
#
#   F1  Fluid::step's start check ignored: a solid refused at the start is
#       stepped anyway (with no token, so without contact) and the step
#       returns Ok.
#   F2  the check at each contact read dropped: the solid keeps its contact
#       after the field lost its clearance (and the step returns Ok).
#   F3  the resident's start check ignored: it sets the body frames and
#       steps before the water refuses, so its state moves.
#   F4  the resident's read-time refusal not reported.
#   F5  FluidParticipant::couple reports a wall refusal as a pose refusal.
#   F6  Fluid::add_body_in_frame reports a wall refusal as a pose refusal.
#   F7  BoundaryMap::from_sdf accepts walls with a positive clearance (the
#       rule the docs of with_sdf_body once stated): only the add test at
#       clearance 0.25 sees it.
#   F8  the check at the normal read that splits two solids' density push
#       dropped: the wall's split goes on after its field lost its
#       clearance (against tests/analytic_fluid_solid_refusal.rs's two-solid
#       case).
#
# Prints one line per probe:
#
#   MUT|<name>|<test>|exit=<code>|<KILLED|SURVIVED|UNVIABLE|NOTHING|BAD_MUTATION|BASE_FAILED|NOT_RESTORED>
#
# and exits 0 only when every probe is KILLED and 8 lines were printed. Run
# from the repository root:
#
#   bash scripts/fluid_solid_mutants.sh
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
        -- --locked --profile ci-test --test analytic_fluid_solid_refusal "$test" -- --exact \
        > "/tmp/mut-$name.log" 2>&1
    local rc=$?
    echo "MUT|$name|$test|exit=$rc|$(verdict "$rc")"
    count=$((count + 1))
    [ "$rc" = 0 ] || fail=1
}

probe F1_start_check_ignored src/fluid.rs a_clearance_lowered_after_add_is_refused_at_the_start_of_the_step \
    $'        self.check_solids()?;' \
    $'        let _ = self.check_solids();'
probe F2_read_check_dropped src/fluid.rs a_clearance_lowered_during_the_step_stops_that_solids_contact_and_the_step_finishes \
    $'        if !self.checked_body_read(k) {\n            return None;\n        }\n        body_contact(' \
    $'        if false {\n            return None;\n        }\n        body_contact('
probe F3_resident_start_check_ignored src/fluid_participant.rs a_coupled_solid_without_clearance_faults_the_resident_before_any_write \
    $'            .check_solids_refusal()\n            .map_err(|_| ParticipantFault::Walled)?;' \
    $'            .check_solids_refusal()\n            .map_err(|_| ParticipantFault::Walled)\n            .ok();'
probe F4_resident_read_refusal_unreported src/fluid_participant.rs a_coupled_solid_refused_at_a_read_faults_the_resident_after_its_substep \
    $'        if refused_at_read {' \
    $'        if false && refused_at_read {'
probe F5_couple_reports_pose src/fluid_participant.rs coupling_a_solid_without_clearance_is_refused_as_walled \
    $'                crate::fluid::MovingBodyRefusal::Walled(r) => FluidParticipantError::Walled(r),' \
    $'                crate::fluid::MovingBodyRefusal::Walled(_) => FluidParticipantError::ColliderPose,'
probe F6_add_reports_pose src/fluid.rs a_moving_solid_without_clearance_is_refused_when_it_is_added \
    $'        .map_err(MovingBodyRefusal::Walled)?;' \
    $'        .map_err(|_| MovingBodyRefusal::ColliderPose)?;'

probe F7_map_accepts_positive_clearance src/fluid_boundary_map.rs a_solid_with_walls_is_refused_when_added_even_with_a_positive_clearance \
    $'        if let Some(refusal) = crate::sdf_collider::walled_refusal(&*sdf.field) {' \
    $'        if let Some(refusal) = crate::sdf_collider::walled_refusal(&*sdf.field).filter(|r| !matches!(r, crate::sdf_collider::WalledFieldRefusal::Walled { clearance } if *clearance > 0.0)) {'
probe F8_split_read_check_dropped src/fluid.rs a_clearance_lowered_at_a_split_read_stops_that_solids_reads_and_the_step_finishes \
    $'            self.checked_body_read(k)\n                .then(|| self.bodies[k].normal_world_read(p))' \
    $'            Some(self.bodies[k].normal_world_read(p))'

if [ "$count" != 8 ]; then
    echo "MUT-COUNT|$count of 8"
    fail=1
fi
exit "$fail"
