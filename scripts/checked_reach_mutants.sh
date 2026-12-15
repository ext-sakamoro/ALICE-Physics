#!/usr/bin/env bash
# Mutations of the checked reach of a walled SDF read: the re-read at every
# read (C01), the landing step's working copy (C02: the step computed in
# place, the shape before the copy), the margin bound of the world step's
# start check (C03: the shape reach alone), the TGS width of that bound (C04:
# the substep width under TGS too), the fault a refused read within the step
# records (C05: dropped) and the working copy's rng (C06: the caller's rng
# advanced on a refusal), and the reach rule disabled so that no check
# refuses (C07a-d, against the entry tests whose single-site mutants are
# equivalent, see scripts/walled_entry_mutants.sh), the old walled rule that
# read a NaN clearance as no walls (C08) and a union that hides a NaN part
# (C09), a token read on another collider or at another scale (C10, C11:
# read anyway), and a landing target that changed its answer about the held
# point (C12: not reported). Each runs through
# scripts/mutant_probe.py (exact
# test name, base run first) and prints
#
#   MUT|<name>|<test>|exit=<code>|<KILLED|SURVIVED|UNVIABLE|NOTHING|BAD_MUTATION|BASE_FAILED|NOT_RESTORED>
#
# and the script exits 0 only when every probe is KILLED and 15 lines were
# printed. Run from the repository root:
#
#   bash scripts/checked_reach_mutants.sh
#
# Author: Moroya Sakamoto
set -u
cd "$(dirname "$0")/.." || exit 9

verdict() {
    case "$1" in
        0) echo KILLED ;; 2) echo SURVIVED ;; 3) echo UNVIABLE ;; 4) echo NOTHING ;;
        5) echo BAD_MUTATION ;; 6) echo BASE_FAILED ;; 7) echo NOT_RESTORED ;; 8) echo KILLED_BY_OTHER_PANIC ;; *) echo "EXIT_$1" ;;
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

probe C01_reread_skipped src/sdf_collider.rs \
    sdf_collider::tests::a_token_is_refused_when_the_clearance_was_lowered_after_its_check \
    $'        reach_refusal(field, scale, reach).map_or(Ok(()), Err)\n    }' \
    $'        let _ = (field, reach);\n        Ok(())\n    }' \
    --lib
probe C02_landing_in_place src/particle.rs \
    a_field_lowered_between_two_reads_of_a_landing_step_leaves_everything_as_it_was \
    $'        self.scratch_particles.clone_from(&self.particles);\n        self.scratch_emitters.clone_from(&self.emitters);\n        self.scratch_on_surface.clone_from(&self.on_surface);\n        self.swap_scratch();\n        let mut work_rng = rng.clone();\n        let result = pass(self, &mut work_rng);\n        if result.is_ok() {\n            *rng = work_rng;\n        } else {\n            // the originals back; the copy goes back to scratch\n            self.swap_scratch();\n        }\n        result' \
    $'        pass(self, rng)' \
    --test analytic_walled_field_entries
probe C03_step_bound_dropped src/solver.rs \
    a_moving_body_is_refused_at_the_start_of_the_step_with_nothing_written \
    $'                Some((dt, h)) => shape + self.step_margin_bound(body, sdf, dt, h),' \
    $'                Some((_dt, _h)) => shape,' \
    --test analytic_walled_step_refusal
probe C04_tgs_width_dropped src/solver/participants.rs \
    the_tgs_step_bounds_the_margin_with_the_tick_width \
    $'        #[cfg(feature = "std")]\n        if matches!(self.config.solver_backend, super::SolverBackend::Tgs) {\n            return dt;\n        }\n        dt / Fix128::from_int(self.config.substeps as i64)' \
    $'        dt / Fix128::from_int(self.config.substeps as i64)' \
    --test analytic_walled_step_refusal
probe C05_step_fault_dropped src/solver.rs \
    a_speed_the_bound_does_not_cover_is_refused_where_the_contact_is_read \
    $'            if let Some(fault) = refused {\n                self.record_fault(fault);\n            }' \
    $'            let _ = refused;' \
    --test analytic_walled_step_refusal
probe C06_rng_kept_on_refusal src/particle.rs \
    a_field_lowered_between_two_reads_of_a_landing_step_leaves_everything_as_it_was \
    $'        if result.is_ok() {\n            *rng = work_rng;\n        } else {' \
    $'        *rng = work_rng;\n        if result.is_ok() {\n        } else {' \
    --test analytic_walled_field_entries

# the reach rule disabled: no check refuses at the entry nor at the read
OFF_FROM=$'    if !field.query_walled() {\n        return None;\n    }\n    let clearance = field.query_wall_clearance() * scale;'
OFF_TO=$'    if field.query_walled() || !field.query_walled() {\n        return None;\n    }\n    let clearance = field.query_wall_clearance() * scale;'
probe C07a_rule_off_point src/sdf_collider.rs a_point_contact_refuses_a_wrapper_over_walls \
    "$OFF_FROM" "$OFF_TO" --test analytic_walled_field_entries
probe C07b_rule_off_aabb src/sdf_collider.rs collide_aabb_sdf_refuses_walls_declared_after_the_collider_was_built \
    "$OFF_FROM" "$OFF_TO" --test analytic_walled_field_entries
probe C07c_rule_off_ray src/sdf_collider.rs ray_march_refuses_a_wrapper_over_walls \
    "$OFF_FROM" "$OFF_TO" --test analytic_walled_field_entries
probe C07d_rule_off_caster src/sdf_collider.rs ray_casts_and_a_lidar_scan_refuse_walls_declared_after_the_collider_was_added \
    "$OFF_FROM" "$OFF_TO" --test analytic_walled_field_entries

# the old rule: a clearance that is not finite (NaN) reads as no walls
probe C08_nan_reads_as_no_walls src/sdf_collider.rs a_clearance_of_zero_is_no_clearance_even_for_a_point \
    $'    fn walled(&self) -> bool {\n        self.wall_clearance() != f32::INFINITY\n    }' \
    $'    fn walled(&self) -> bool {\n        self.wall_clearance().is_finite()\n    }' \
    --test analytic_walled_field_entries
# a union's NaN part hidden behind the other part's clearance
probe C09_union_hides_nan src/sdf_collider.rs a_clearance_of_zero_is_no_clearance_even_for_a_point \
    $'        nan_min(self.a.wall_clearance(), self.b.wall_clearance())' \
    $'        crate::det_math::min(self.a.wall_clearance(), self.b.wall_clearance())' \
    --test analytic_walled_field_entries
# a token read on another collider, or at another scale, read anyway
probe C10_token_collider_unchecked src/sdf_collider.rs \
    sdf_collider::tests::a_token_read_on_another_collider_is_refused \
    $'        if self.collider != Some(sdf.id) {' \
    $'        if false && self.collider != Some(sdf.id) {' \
    --lib
probe C11_token_scale_unchecked src/sdf_collider.rs \
    sdf_collider::tests::a_token_read_at_another_scale_is_refused \
    $'        if self.scale_bits != scale.to_bits() {' \
    $'        if false && self.scale_bits != scale.to_bits() {' \
    --lib
# a target that changed its answer about the held point, not reported
probe C12_probe_changed_unreported src/particle.rs \
    a_target_that_changes_its_answer_about_a_point_is_refused \
    $'                    if refused.get().is_none() {\n                        refused.set(Some(LandingRefusal::ProbeChanged {' \
    $'                    if false && refused.get().is_none() {\n                        refused.set(Some(LandingRefusal::ProbeChanged {' \
    --test analytic_walled_field_entries

if [ "$count" != 15 ]; then
    echo "MUT-COUNT|$count of 15"
    fail=1
fi
exit "$fail"
