#!/usr/bin/env bash
# The mutants of the unit tests of the walled-field refusals (in the lib, so
# the lib coverage counts them): one per refusal family, the check dropped or
# its answer not returned, each through scripts/mutant_probe.py (the test's
# exact name, the base run first).
#
# Run from a clean tree:
#   scripts/walled_unit_mutants.sh            every mutant
#   scripts/walled_unit_mutants.sh 0 2        the even ones of two shares
#   scripts/walled_unit_mutants.sh --check    each mutation's text occurs once (no build)
#
# Prints one line MUT|name|test|exit=N|verdict per mutant and a count line, and
# exits 0 only when every mutant of the share is KILLED and the number run is
# the share's.
#
# Author: Moroya Sakamoto
set -u
cd "$(dirname "$0")/.." || exit 9
check=0
if [ "${1:-}" = --check ]; then check=1; shift; fi
share=${1:-0}
shares=${2:-1}
TOTAL=14
verdict() {
    case "$1" in
        0) echo KILLED ;; 2) echo SURVIVED ;; 3) echo UNVIABLE ;; 4) echo NOTHING ;;
        5) echo BAD_MUTATION ;; 6) echo BASE_FAILED ;; 7) echo NOT_RESTORED ;; *) echo "EXIT_$1" ;;
    esac
}
fail=0
seen=0
run=0
probe() { # name file test from to
    local name=$1 file=$2 test=$3 from=$4 to=$5 rc
    seen=$((seen + 1))
    if [ "$check" = 1 ]; then
        python3 -c 'import sys; n = open(sys.argv[1], encoding="utf-8").read().count(sys.argv[2]); sys.exit(0 if n == 1 else 1)' "$file" "$from"
        rc=$?
        echo "ANCHOR|$name|$([ "$rc" = 0 ] && echo once || echo NOT_ONCE)"
        run=$((run + 1))
        [ "$rc" = 0 ] || fail=1
        return 0
    fi
    [ $(((seen - 1) % shares)) = "$share" ] || return 0
    python3 scripts/mutant_probe.py --file "$file" --from "$from" --to "$to" --base \
        -- --locked --profile ci-test --lib "$test" -- --exact \
        > "${TMPDIR:-/tmp}/mut-unit-$name.log" 2>&1
    rc=$?
    echo "MUT|$name|$test|exit=$rc|$(verdict "$rc")"
    run=$((run + 1))
    [ "$rc" = 0 ] || fail=1
}

probe brush_stiffness src/vehicle_dynamics/tire.rs \
    vehicle_dynamics::tire::tests::brush_try_new_names_the_first_stiffness_not_positive \
    $'            if stiffness <= Fix128::ZERO {\n                return Err(BrushTireError::StiffnessNotPositive' \
    $'            if false {\n                return Err(BrushTireError::StiffnessNotPositive'
probe mf_curvature src/vehicle_dynamics/tire.rs \
    vehicle_dynamics::tire::tests::magic_formula_try_new_names_the_first_coefficient_outside_the_sign_condition \
    $'    if e > Fix128::ONE {\n        return Err(MagicFormulaTireError::CurvatureOverOne' \
    $'    if false {\n        return Err(MagicFormulaTireError::CurvatureOverOne'
probe modifier_walled_at_new src/sim_modifier.rs \
    sim_modifier::tests::the_wrappers_refuse_a_field_with_walls_naming_its_clearance \
    $'    if original.walled() {\n        Err(WalledFieldRefusal::Walled {' \
    $'    if false {\n        Err(WalledFieldRefusal::Walled {'
probe modifier_walls_gained_later src/sim_modifier.rs \
    sim_modifier::tests::a_wrapper_reports_the_walls_its_field_declares_later_with_no_clearance \
    $'        if self.original.walled() {\n            0.0\n        } else {\n            f32::INFINITY\n        }\n    }\n}\n\n// ============================================================================\n// SingleModifiedSdf' \
    $'        if self.original.walled() {\n            f32::INFINITY\n        } else {\n            f32::INFINITY\n        }\n    }\n}\n\n// ============================================================================\n// SingleModifiedSdf'
probe gpu_radius_covered src/gpu_sdf.rs \
    gpu_sdf::tests::contacts_are_refused_past_the_radius_the_field_was_read_for \
    $'let covered = collision_radius <= checked;' \
    $'let covered = true;'
probe trace_reach src/sdf_ccd.rs \
    sdf_ccd::tests::a_sphere_trace_refuses_by_name_and_returns_none_without_a_hit \
    $'    if let Some(refusal) = crate::sdf_collider::reach_refusal(field, frame.scale_f32(), radius_f32)\n    {\n        return Err(refusal);' \
    $'    if let Some(refusal) = crate::sdf_collider::reach_refusal(field, frame.scale_f32(), radius_f32)\n    {\n        let _ = refusal;'
probe march_step_limit src/sdf_ccd.rs \
    sdf_ccd::tests::a_ray_march_refuses_by_name_and_returns_none_without_a_hit \
    $'            let local = sdf.field.step_limit(lx, ly, lz, ldir.0, ldir.1, ldir.2);\n            if let Some(refusal) = crate::sdf_collider::step_limit_refusal(local) {\n                return Err(refusal);' \
    $'            let local = sdf.field.step_limit(lx, ly, lz, ldir.0, ldir.1, ldir.2);\n            if let Some(refusal) = crate::sdf_collider::step_limit_refusal(local) {\n                let _ = refusal;'
probe batch_pair src/sdf_ccd.rs \
    sdf_ccd::tests::a_batch_sweep_names_the_refused_pair \
    $'                })?;\n            if let Some(toi) = hit {' \
    $'                })\n                .unwrap_or(None);\n            if let Some(toi) = hit {'
probe world_field_clearance src/sdf_character.rs \
    sdf_character::tests::the_world_field_takes_the_smallest_clearance_and_limit_of_its_walled_colliders \
    $'crate::sdf_collider::nan_min(acc, c.field.wall_clearance() * c.frame().scale_f32())' \
    $'{ let _ = c; acc }'
probe locomotion_refusal src/sdf_character.rs \
    sdf_character::tests::the_locomotion_context_is_read_on_the_ground_and_refused_on_a_narrow_walled_field \
    $'let (is_grounded, slope_radians) = match self.ground_contact(field)? {' \
    $'let (is_grounded, slope_radians) = match self.ground_contact(field).unwrap_or(None) {'
probe fluid_solid src/fluid.rs \
    fluid::walled_solid_tests::a_solid_that_gains_walls_with_no_clearance_is_refused_by_index_before_a_step \
    $'            match crate::sdf_collider::checked_reach_of(b.sdf(), 0.0) {\n                Ok(token) => self.body_tokens.push(Some(token)),\n                Err(refusal) => {\n                    self.body_tokens.clear();\n                    return Err(FluidBodyRefusal { body, refusal });' \
    $'            match crate::sdf_collider::checked_reach_of(b.sdf(), 0.0) {\n                Ok(token) => self.body_tokens.push(Some(token)),\n                Err(refusal) => {\n                    self.body_tokens.clear();\n                    let _ = (body, refusal);'
probe fluid_container src/fluid.rs \
    fluid::walled_solid_tests::a_container_that_gains_walls_with_no_clearance_is_refused_by_index_before_a_step \
    $'            return Err(FluidSdfStepRefusal::Collider(refusal));' \
    $'            let _ = refusal;'
probe world_add src/solver.rs \
    solver::walled_sdf_tests::a_walled_collider_is_refused_at_add_for_the_first_body_it_does_not_cover \
    $'        if let Some(refusal) = self.walled_body_refusal(&collider, None) {\n            return Err(refusal);' \
    $'        if let Some(refusal) = self.walled_body_refusal(&collider, None) {\n            let _ = refusal;'
probe world_step_margin src/solver.rs \
    solver::walled_sdf_tests::a_step_is_refused_for_a_body_whose_reach_with_its_margin_passes_the_clearance \
    $'Some((dt, h)) => shape + self.step_margin_bound(body, sdf, dt, h),' \
    $'Some(_) => shape,'

if [ "$check" = 1 ]; then
    echo "ANCHOR-COUNT|$run of $TOTAL"
    [ "$seen" = "$TOTAL" ] && [ "$run" = "$TOTAL" ] || fail=1
    exit "$fail"
fi
want=$(((TOTAL + shares - 1 - share) / shares))
echo "MUT-COUNT|$run of $want (share $share of $shares, $seen mutants)"
[ "$seen" = "$TOTAL" ] && [ "$run" = "$want" ] && [ "$run" -gt 0 ] || fail=1
exit "$fail"
