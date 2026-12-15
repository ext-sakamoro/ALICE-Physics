#!/usr/bin/env bash
# The mutants of tests/analytic_walled_read_sweep.rs: for each read of an SDF
# field that the test checks, the check dropped, and for each read used away
# from its point, its reach passed as 0 (or too short). Each goes through
# scripts/mutant_probe.py (the test's exact name, the base run first).
#
# Run from a clean tree:
#   scripts/walled_read_sweep_mutants.sh            every mutant
#   scripts/walled_read_sweep_mutants.sh 0 2        the even ones of two shares
#
# Prints one line MUT|name|test|exit=N|verdict per mutant and a count line, and
# exits 0 only when every mutant of the share is KILLED and the number run is
# the share's.
#
# Author: Moroya Sakamoto
set -u
cd "$(dirname "$0")/.." || exit 9
share=${1:-0}
shares=${2:-1}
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
    [ $(((seen - 1) % shares)) = "$share" ] || return 0
    python3 scripts/mutant_probe.py --file "$file" --from "$from" --to "$to" --base \
        -- --locked --profile ci-test --features mpm2d --test analytic_walled_read_sweep "$test" -- --exact \
        > "${TMPDIR:-/tmp}/mut-sweep-$name.log" 2>&1
    rc=$?
    echo "MUT|$name|$test|exit=$rc|$(verdict "$rc")"
    run=$((run + 1))
    [ "$rc" = 0 ] || fail=1
}

probe cloth_distance src/cloth.rs every_read_of_a_cloth_step_is_checked \
    $'enumerate() {\n                if !reads.readable(sdf, k, thickness) {' \
    $'enumerate() {\n                if false {'
probe cloth_normal src/cloth.rs every_read_of_a_cloth_step_is_checked \
    $'if dist < thickness {\n                    if !reads.readable(sdf, k, thickness) {' \
    $'if dist < thickness {\n                    if false {'
probe cloth_distance_reach src/cloth.rs every_read_of_a_cloth_step_is_checked \
    $'enumerate() {\n                if !reads.readable(sdf, k, thickness) {' \
    $'enumerate() {\n                if !reads.readable(sdf, k, 0.0) {'
probe cloth_normal_reach src/cloth.rs every_read_of_a_cloth_step_is_checked \
    $'if dist < thickness {\n                    if !reads.readable(sdf, k, thickness) {' \
    $'if dist < thickness {\n                    if !reads.readable(sdf, k, 0.0) {'
probe deformable_distance src/deformable.rs every_read_of_a_deformable_step_is_checked \
    $'enumerate() {\n                if !reads.readable(sdf, k, 0.0) {' \
    $'enumerate() {\n                if false {'
probe deformable_normal src/deformable.rs every_read_of_a_deformable_step_is_checked \
    $'if dist < 0.0 {\n                    if !reads.readable(sdf, k, 0.0) {' \
    $'if dist < 0.0 {\n                    if false {'
probe container_distance src/fluid.rs every_read_of_a_fluid_container_is_checked \
    $'mut readable: impl FnMut() -> bool,\n) -> Option<(Vec3Fix, Vec3Fix)> {\n    let (lx, ly, lz) = sdf.world_to_local(p);\n    if !readable() {' \
    $'mut readable: impl FnMut() -> bool,\n) -> Option<(Vec3Fix, Vec3Fix)> {\n    let (lx, ly, lz) = sdf.world_to_local(p);\n    if false {'
probe container_normal src/fluid.rs every_read_of_a_fluid_container_is_checked \
    $'    if !wrong_side {\n        return None;\n    }\n    if !readable() {' \
    $'    if !wrong_side {\n        return None;\n    }\n    if false {'
probe container_refusal_after_solid src/fluid.rs a_fluid_step_returns_the_containers_refusal_and_keeps_none \
    $'        reads.finish().map_err(FluidSdfStepRefusal::Collider)?;\n        self.solids_result().map_err(FluidSdfStepRefusal::Body)\n' \
    $'        self.solids_result().map_err(FluidSdfStepRefusal::Body)?;\n        reads.finish().map_err(FluidSdfStepRefusal::Collider)\n'
probe solid_refusal_left_over src/fluid.rs a_fluid_step_returns_the_containers_refusal_and_keeps_none \
    $'        self.body_tokens.clear();\n        self.body_refusal = None;\n' \
    $'        self.body_tokens.clear();\n'
probe container_refusal_dropped src/fluid.rs every_read_of_a_fluid_container_is_checked \
    $'        reads.finish().map_err(FluidSdfStepRefusal::Collider)?;' \
    $'        drop(reads);'
probe frame_solid_distance src/fluid.rs every_read_of_a_fluid_solid_is_checked \
    $'    let (lx, ly, lz) = sdf.world_to_local(frame.to_body(p));\n    if !readable() {' \
    $'    let (lx, ly, lz) = sdf.world_to_local(frame.to_body(p));\n    if false {'
probe frame_solid_normal src/fluid.rs every_read_of_a_fluid_solid_is_checked \
    $'    if dist >= 0.0 {\n        return None;\n    }\n    if !readable() {' \
    $'    if dist >= 0.0 {\n        return None;\n    }\n    if false {'
probe manifold_centre_read src/sdf_manifold.rs every_read_of_a_manifold_is_checked \
    $'let _centre_read = crate::sdf_collider::checked_reach_of(sdf, reach)?;' \
    $'let _centre_read = crate::sdf_collider::checked_reach_of(sdf, reach).ok();'
probe manifold_centre_read_reach src/sdf_manifold.rs every_read_of_a_manifold_is_checked \
    $'let _centre_read = crate::sdf_collider::checked_reach_of(sdf, reach)?;' \
    $'let _centre_read = crate::sdf_collider::checked_reach_of(sdf, 0.0)?;'
probe manifold_centre_normal_read src/sdf_manifold.rs every_read_of_a_manifold_is_checked \
    $'let _centre_normal_read = crate::sdf_collider::checked_reach_of(sdf, reach)?;' \
    $'let _centre_normal_read = crate::sdf_collider::checked_reach_of(sdf, reach).ok();'
probe manifold_centre_normal_read_reach src/sdf_manifold.rs every_read_of_a_manifold_is_checked \
    $'let _centre_normal_read = crate::sdf_collider::checked_reach_of(sdf, reach)?;' \
    $'let _centre_normal_read = crate::sdf_collider::checked_reach_of(sdf, 0.0)?;'
probe manifold_sample_read src/sdf_manifold.rs every_read_of_a_manifold_is_checked \
    $'let _sample_read = crate::sdf_collider::checked_reach_of(sdf, sample_reach)?;' \
    $'let _sample_read = crate::sdf_collider::checked_reach_of(sdf, sample_reach).ok();'
probe manifold_sample_read_reach src/sdf_manifold.rs every_read_of_a_manifold_is_checked \
    $'let _sample_read = crate::sdf_collider::checked_reach_of(sdf, sample_reach)?;' \
    $'let _sample_read = crate::sdf_collider::checked_reach_of(sdf, 0.0)?;'
probe manifold_sample_normal_read src/sdf_manifold.rs every_read_of_a_manifold_is_checked \
    $'let _sample_normal_read = crate::sdf_collider::checked_reach_of(sdf, sample_reach)?;' \
    $'let _sample_normal_read = crate::sdf_collider::checked_reach_of(sdf, sample_reach).ok();'
probe manifold_sample_normal_read_reach src/sdf_manifold.rs every_read_of_a_manifold_is_checked \
    $'let _sample_normal_read = crate::sdf_collider::checked_reach_of(sdf, sample_reach)?;' \
    $'let _sample_normal_read = crate::sdf_collider::checked_reach_of(sdf, 0.0)?;'
probe manifold_negative_min_depth src/sdf_manifold.rs a_manifold_that_keeps_samples_outside_reads_that_much_further \
    $'let sample_reach = reach + outside;' \
    $'let sample_reach = reach;'
probe point_distance src/sdf_collider.rs every_read_of_a_box_contact_is_checked \
    $'    // Early-out: distance only (1 eval instead of 5)\n    token.read(field, frame.scale_f32(), margin)?;' \
    $'    // Early-out: distance only (1 eval instead of 5)\n    token.read(field, frame.scale_f32(), margin).ok();'
probe point_normal src/sdf_collider.rs every_read_of_a_box_contact_is_checked \
    $'    // Only compute normal for penetrating points (4 additional evals)\n    token.read(field, frame.scale_f32(), margin)?;' \
    $'    // Only compute normal for penetrating points (4 additional evals)\n    token.read(field, frame.scale_f32(), margin).ok();'
probe sphere_distance src/sdf_collider.rs every_read_of_a_capsule_contact_is_checked \
    $'    // Early-out: distance only (1 eval)\n    token.read(field, frame.scale_f32(), sphere_reach(radius, margin))?;' \
    $'    // Early-out: distance only (1 eval)\n    token.read(field, frame.scale_f32(), sphere_reach(radius, margin)).ok();'
probe sphere_normal src/sdf_collider.rs every_read_of_a_capsule_contact_is_checked \
    $'    // Only compute normal for penetrating spheres (4 additional evals)\n    token.read(field, frame.scale_f32(), sphere_reach(radius, margin))?;' \
    $'    // Only compute normal for penetrating spheres (4 additional evals)\n    token.read(field, frame.scale_f32(), sphere_reach(radius, margin)).ok();'
probe support_normal_reach src/body_collider.rs every_read_of_a_shaped_body_in_a_world_step_is_checked \
    $'        token.read_collider(sdf, margin)?;\n        let (nx' \
    $'        token.read_collider(sdf, 0.0)?;\n        let (nx'
probe point_distance_reach src/sdf_collider.rs every_read_of_a_shaped_body_in_a_world_step_is_checked \
    $'    // Early-out: distance only (1 eval instead of 5)\n    token.read(field, frame.scale_f32(), margin)?;' \
    $'    // Early-out: distance only (1 eval instead of 5)\n    token.read(field, frame.scale_f32(), 0.0)?;'
probe point_normal_reach src/sdf_collider.rs every_read_of_a_shaped_body_in_a_world_step_is_checked \
    $'    // Only compute normal for penetrating points (4 additional evals)\n    token.read(field, frame.scale_f32(), margin)?;' \
    $'    // Only compute normal for penetrating points (4 additional evals)\n    token.read(field, frame.scale_f32(), 0.0)?;'
probe support_normal src/body_collider.rs every_read_of_a_shaped_body_in_a_world_step_is_checked \
    $'        token.read_collider(sdf, margin)?;\n        let (nx' \
    $'        let _ = token.read_collider(sdf, margin);\n        let (nx'
probe ray_distance src/sdf_ccd.rs every_read_of_a_march_is_checked \
    $'        token.read_collider(sdf, 0.0)?;\n        let dist' \
    $'        let _ = token.read_collider(sdf, 0.0);\n        let dist'
probe ray_normal src/sdf_ccd.rs every_read_of_a_march_is_checked \
    $'            token.read_collider(sdf, 0.0)?;\n            let (nx' \
    $'            let _ = token.read_collider(sdf, 0.0);\n            let (nx'
probe ray_limit src/sdf_ccd.rs every_read_of_a_march_is_checked \
    $'            token.read_collider(sdf, 0.0)?;\n            let ldir' \
    $'            let _ = token.read_collider(sdf, 0.0);\n            let ldir'
probe sphere_trace_distance_read src/sdf_ccd.rs every_read_of_a_march_is_checked \
    $'let _distance_read = crate::sdf_collider::checked_reach(field, scale, radius_f32)?;' \
    $'let _distance_read = crate::sdf_collider::checked_reach(field, scale, radius_f32).ok();'
probe sphere_trace_distance_read_reach src/sdf_ccd.rs every_read_of_a_march_is_checked \
    $'let _distance_read = crate::sdf_collider::checked_reach(field, scale, radius_f32)?;' \
    $'let _distance_read = crate::sdf_collider::checked_reach(field, scale, 0.0)?;'
probe sphere_trace_normal_read src/sdf_ccd.rs every_read_of_a_march_is_checked \
    $'let _normal_read = crate::sdf_collider::checked_reach(field, scale, radius_f32)?;' \
    $'let _normal_read = crate::sdf_collider::checked_reach(field, scale, radius_f32).ok();'
probe sphere_trace_normal_read_reach src/sdf_ccd.rs every_read_of_a_march_is_checked \
    $'let _normal_read = crate::sdf_collider::checked_reach(field, scale, radius_f32)?;' \
    $'let _normal_read = crate::sdf_collider::checked_reach(field, scale, 0.0)?;'
probe sphere_trace_limit_read src/sdf_ccd.rs every_read_of_a_march_is_checked \
    $'let _limit_read = crate::sdf_collider::checked_reach(field, scale, radius_f32)?;' \
    $'let _limit_read = crate::sdf_collider::checked_reach(field, scale, radius_f32).ok();'
probe sphere_trace_limit_read_reach src/sdf_ccd.rs every_read_of_a_march_is_checked \
    $'let _limit_read = crate::sdf_collider::checked_reach(field, scale, radius_f32)?;' \
    $'let _limit_read = crate::sdf_collider::checked_reach(field, scale, 0.0)?;'
probe road src/vehicle_dynamics/surface.rs every_read_of_a_road_probe_is_checked \
    $'-> Result<Option<(Fix128, Vec3Fix)>, WalledFieldRefusal> {\n        if let Some(refusal) = self.refusal() {' \
    $'-> Result<Option<(Fix128, Vec3Fix)>, WalledFieldRefusal> {\n        if let Some(refusal) = self.refusal().filter(|_| false) {'
probe thickness_approach src/thin_wall.rs every_read_of_a_thickness_measure_is_checked \
    $'    loop {\n        if let Some(refusal) = crate::sdf_collider::walled_refusal(sdf)' \
    $'    loop {\n        if let Some(refusal) = crate::sdf_collider::walled_refusal(sdf).filter(|_| false)'
probe thickness_march src/thin_wall.rs every_read_of_a_thickness_measure_is_checked \
    $'    for _ in iterations..config.max_iterations {\n        if let Some(refusal) = crate::sdf_collider::walled_refusal(sdf)' \
    $'    for _ in iterations..config.max_iterations {\n        if let Some(refusal) = crate::sdf_collider::walled_refusal(sdf).filter(|_| false)'
probe thickness_point_normal src/thin_wall.rs every_read_of_a_thickness_measure_is_checked \
    $'    for &p in surface_points {\n        if let Some(refusal) = crate::sdf_collider::walled_refusal(sdf)' \
    $'    for &p in surface_points {\n        if let Some(refusal) = crate::sdf_collider::walled_refusal(sdf).filter(|_| false)'
probe surface_sample src/thin_wall.rs every_read_of_a_surface_sampling_is_checked \
    $'            Some(refusal) => return Err(refusal),' \
    $'            Some(_) => None,'
probe surface_segment src/thin_wall.rs a_surface_point_is_interpolated_only_within_the_clearance \
    $'if let Some(refusal) = prev_uncovered.or(uncovered) {' \
    $'if let Some(refusal) = prev_uncovered.or(uncovered).filter(|_| false) {'
probe surface_first_sample_answer src/thin_wall.rs a_crossing_is_refused_by_what_either_of_its_samples_answered \
    $'prev_uncovered.or(uncovered)' \
    $'uncovered.filter(|_| prev_uncovered.is_none())'
probe surface_second_sample_answer src/thin_wall.rs a_crossing_is_refused_by_what_either_of_its_samples_answered \
    $'prev_uncovered.or(uncovered)' \
    $'prev_uncovered'
probe surface_answer_not_kept src/thin_wall.rs a_crossing_is_refused_by_what_either_of_its_samples_answered \
    $'                    prev_uncovered = uncovered;' \
    $'                    prev_uncovered = None;'
probe measure_entry src/thin_wall.rs an_entry_refuses_its_field_before_it_finds_nothing_to_read \
    $'    config: &ThinWallConfig,\n) -> Result<Option<Fix128>, WalledFieldRefusal> {\n    if let Some(refusal) = crate::sdf_collider::walled_refusal(sdf)' \
    $'    config: &ThinWallConfig,\n) -> Result<Option<Fix128>, WalledFieldRefusal> {\n    if let Some(refusal) = crate::sdf_collider::walled_refusal(sdf).filter(|_| false)'
probe analyse_entry src/thin_wall.rs an_entry_refuses_its_field_before_it_finds_nothing_to_read \
    $'    surface_points: &[Vec3Fix],\n    config: &ThinWallConfig,\n) -> Result<ThinWallReport, WalledFieldRefusal> {\n    if let Some(refusal) = crate::sdf_collider::walled_refusal(sdf)' \
    $'    surface_points: &[Vec3Fix],\n    config: &ThinWallConfig,\n) -> Result<ThinWallReport, WalledFieldRefusal> {\n    if let Some(refusal) = crate::sdf_collider::walled_refusal(sdf).filter(|_| false)'
probe chain_read src/thick_chain.rs every_read_of_a_chain_step_is_checked \
    $') -> Result<f32, ThickChainError> {\n    if crate::sdf_collider::walled_refusal(walls).is_some() {' \
    $') -> Result<f32, ThickChainError> {\n    if false {'
probe walls_2d_normal src/mpm2d.rs every_read_of_a_2d_worlds_walls_is_checked \
    $'                if refused.get().is_none() {\n                    refused.set(token.read(sdf, 1.0, 0.0).err());\n                }' \
    $'                if refused.get().is_none() {\n                    let _ = token.read(sdf, 1.0, 0.0);\n                }'
probe walls_2d_distance src/mpm2d.rs every_read_of_a_2d_worlds_walls_is_checked \
    $'checked again\n                refused.set(token.read(sdf, 1.0, 0.0).err());' \
    $'checked again\n                let _ = token.read(sdf, 1.0, 0.0);'
probe density_map_node src/fluid_boundary_map.rs every_read_of_a_density_map_is_checked \
    $'                    if let Some(refusal) = crate::sdf_collider::walled_refusal(&*sdf.field) {' \
    $'                    if let Some(refusal) = crate::sdf_collider::walled_refusal(&*sdf.field).filter(|_| false) {'
probe density_map_entry src/fluid_boundary_map.rs an_entry_refuses_its_field_before_it_finds_nothing_to_read \
    $'    ) -> Result<Self, WalledFieldRefusal> {\n        if let Some(refusal) = crate::sdf_collider::walled_refusal(&*sdf.field) {' \
    $'    ) -> Result<Self, WalledFieldRefusal> {\n        if let Some(refusal) = crate::sdf_collider::walled_refusal(&*sdf.field).filter(|_| false) {'
probe landing_probe_normal src/particle.rs every_read_of_a_landing_and_a_run_off_is_checked \
    $'                if d >= 0.0 {\n                    return None;\n                }\n                if !self.readable(Fix128::ZERO) {' \
    $'                if d >= 0.0 {\n                    return None;\n                }\n                if false {'
probe landing_distance src/particle.rs every_read_of_a_landing_and_a_run_off_is_checked \
    $'    fn distance(&self, point: Vec3Fix, reach: Fix128) -> Option<Fix128> {\n        if !self.readable(reach) {' \
    $'    fn distance(&self, point: Vec3Fix, reach: Fix128) -> Option<Fix128> {\n        let _ = reach;\n        if false {'
probe landing_surface_distance src/particle.rs every_read_of_a_landing_and_a_run_off_is_checked \
    $'reach: Fix128) -> Option<(Vec3Fix, Vec3Fix)> {\n        if !self.readable(reach) {' \
    $'reach: Fix128) -> Option<(Vec3Fix, Vec3Fix)> {\n        if false {'
probe landing_surface_field_normal src/particle.rs every_read_of_a_landing_and_a_run_off_is_checked \
    $'(d.abs() <= reach && self.readable(reach)).then' \
    $'(d.abs() <= reach).then'
probe landing_surface_collider_normal src/particle.rs every_read_of_a_landing_and_a_run_off_is_checked \
    $'if d.abs() > reach || !self.readable(reach) {' \
    $'if d.abs() > reach {'
probe run_off_distance_reach src/particle.rs every_read_of_a_landing_and_a_run_off_is_checked \
    $'fn distance(&self, point: Vec3Fix, reach: Fix128) -> Option<Fix128> {\n        if !self.readable(reach) {' \
    $'fn distance(&self, point: Vec3Fix, reach: Fix128) -> Option<Fix128> {\n        if !self.readable(reach - reach) {'
probe run_off_surface_distance_reach src/particle.rs every_read_of_a_landing_and_a_run_off_is_checked \
    $'reach: Fix128) -> Option<(Vec3Fix, Vec3Fix)> {\n        if !self.readable(reach) {' \
    $'reach: Fix128) -> Option<(Vec3Fix, Vec3Fix)> {\n        if !self.readable(reach - reach) {'
probe run_off_surface_field_normal_reach src/particle.rs every_read_of_a_landing_and_a_run_off_is_checked \
    $'(d.abs() <= reach && self.readable(reach))' \
    $'(d.abs() <= reach && self.readable(reach - reach))'
probe run_off_surface_collider_normal_reach src/particle.rs every_read_of_a_landing_and_a_run_off_is_checked \
    $'if d.abs() > reach || !self.readable(reach) {' \
    $'if d.abs() > reach || !self.readable(reach - reach) {'
probe query_read src/world_shape_query.rs every_read_of_a_world_query_is_checked \
    $'    if !piece.readable() {' \
    $'    if !piece.readable() && piece.refused.take().is_none() {'
probe query_refusal_dropped src/world_shape_query.rs every_read_of_a_world_query_is_checked \
    $'                if let Some(refusal) = read.refused.get() {' \
    $'                if let Some(refusal) = read.refused.get().filter(|_| false) {'
probe destructible_takes_walls src/sdf_destruction.rs a_destructible_field_does_not_hide_the_walls_of_its_original \
    $'walled_refusal(&*original) {' \
    $'walled_refusal(&*original).filter(|_| false) {'
probe force_range_reach src/sdf_force.rs a_bounded_force_reads_within_the_distance_it_acts_over \
    $'SdfForceType::Repel { range, .. } => *range,' \
    $'SdfForceType::Repel { range, .. } => *range - *range,'
probe force_influence_reach src/sdf_force.rs a_bounded_force_reads_within_the_distance_it_acts_over \
    $'        } => *influence_distance,\n    };' \
    $'        } => *influence_distance - *influence_distance,\n    };'
probe attract_takes_walls src/sdf_force.rs an_attracting_force_refuses_every_field_with_walls \
    $'        SdfForceType::Attract { .. } | SdfForceType::Contain { .. } => {' \
    $'        SdfForceType::Attract { .. } => Fix128::ZERO,\n        SdfForceType::Contain { .. } => {'
probe contain_takes_walls src/sdf_force.rs a_containing_force_refuses_every_field_with_walls \
    $'        SdfForceType::Attract { .. } | SdfForceType::Contain { .. } => {' \
    $'        SdfForceType::Contain { .. } => Fix128::ZERO,\n        SdfForceType::Attract { .. } => {'
probe batch_collision_radius_reach src/gpu_sdf.rs a_batch_reads_within_both_its_radii \
    $'let sum = collision_radius + query.radius;' \
    $'let sum = query.radius;'
probe batch_query_radius_reach src/gpu_sdf.rs a_batch_reads_within_both_its_radii \
    $'let sum = collision_radius + query.radius;' \
    $'let sum = collision_radius;'
probe batch_larger_radius src/gpu_sdf.rs a_batch_gives_no_contacts_past_the_radius_it_was_read_for \
    $'            if !covered {' \
    $'            if !covered && false {'
probe batch_nan_radius src/gpu_sdf.rs a_batch_gives_no_contacts_past_the_radius_it_was_read_for \
    $'let covered = collision_radius <= checked;' \
    $'let covered = !(collision_radius > checked);'
probe batch_output_space_keeps_radius src/gpu_sdf.rs a_batch_gives_no_contacts_past_the_radius_it_was_read_for \
    $'pub fn prepare_output(&mut self) {\n        self.checked_radius = None;' \
    $'pub fn prepare_output(&mut self) {'
probe batch_output_bytes_keep_radius src/gpu_sdf.rs a_batch_gives_no_contacts_past_the_radius_it_was_read_for \
    $'pub fn result_bytes_mut(&mut self) -> &mut [u8] {\n        self.checked_radius = None;' \
    $'pub fn result_bytes_mut(&mut self) -> &mut [u8] {'
probe batch_forgets_radius src/gpu_sdf.rs a_batch_gives_no_contacts_past_the_radius_it_was_read_for \
    $'    batch.checked_radius = Some(collision_radius);' \
    $'    batch.checked_radius = None;'
probe mesh_reach_one_cell src/sdf_fem_mesh.rs the_conforming_mesh_reads_within_a_cells_diagonal \
    $'let reach = LATTICE_REACH * cell;' \
    $'let reach = cell;'
probe character_push_distance_reach src/character.rs the_character_reads_reach_its_radius_and_its_probe \
    $'                let _distance_read = checked_sdf(sdf, i, threshold)?;' \
    $'                let _distance_read = checked_sdf(sdf, i, 0.0)?;'
probe character_push_normal_reach src/character.rs the_character_reads_reach_its_radius_and_its_probe \
    $'                    let _normal_read = checked_sdf(sdf, i, threshold)?;' \
    $'                    let _normal_read = checked_sdf(sdf, i, 0.0)?;'
probe character_stair_reach src/character.rs the_character_reads_reach_its_radius_and_its_probe \
    $'            let _distance_read = checked_sdf(sdf, i, radius)?;' \
    $'            let _distance_read = checked_sdf(sdf, i, 0.0)?;'
probe character_ground_distance_reach src/character.rs the_character_reads_reach_its_radius_and_its_probe \
    $'            let _distance_read = checked_sdf(sdf, i, reach)?;' \
    $'            let _distance_read = checked_sdf(sdf, i, 0.0)?;'
probe character_ground_normal_reach src/character.rs the_character_reads_reach_its_radius_and_its_probe \
    $'                let _normal_read = checked_sdf(sdf, i, reach)?;' \
    $'                let _normal_read = checked_sdf(sdf, i, 0.0)?;'
probe sphere_character_distance_reach src/sdf_character.rs the_sdf_character_reads_reach_its_band_and_its_probe \
    $'let _distance_read = crate::sdf_collider::checked_reach(field, 1.0, reach)?;' \
    $'let _distance_read = crate::sdf_collider::checked_reach(field, 1.0, 0.0)?;'
probe sphere_character_normal_reach src/sdf_character.rs the_sdf_character_reads_reach_its_band_and_its_probe \
    $'let _normal_read = crate::sdf_collider::checked_reach(field, 1.0, reach)?;' \
    $'let _normal_read = crate::sdf_collider::checked_reach(field, 1.0, 0.0)?;'
probe sphere_character_last_reach src/sdf_character.rs the_sdf_character_reads_reach_its_band_and_its_probe \
    $'let _last_read = crate::sdf_collider::checked_reach(field, 1.0, reach)?;' \
    $'let _last_read = crate::sdf_collider::checked_reach(field, 1.0, 0.0)?;'
probe sphere_character_snap_distance_reach src/sdf_character.rs the_sdf_character_reads_reach_its_band_and_its_probe \
    $'let _distance_read = crate::sdf_collider::checked_reach(field, 1.0, band)?;' \
    $'let _distance_read = crate::sdf_collider::checked_reach(field, 1.0, 0.0)?;'
probe sphere_character_snap_normal_reach src/sdf_character.rs the_sdf_character_reads_reach_its_band_and_its_probe \
    $'let _normal_read = crate::sdf_collider::checked_reach(field, 1.0, band)?;' \
    $'let _normal_read = crate::sdf_collider::checked_reach(field, 1.0, 0.0)?;'
probe sphere_character_ground_distance_reach src/sdf_character.rs the_sdf_character_reads_reach_its_band_and_its_probe \
    $'let _distance_read =\n            crate::sdf_collider::checked_reach(field, 1.0, self.ground_probe_epsilon)?;' \
    $'let _distance_read =\n            crate::sdf_collider::checked_reach(field, 1.0, 0.0)?;'
probe sphere_character_ground_normal_reach src/sdf_character.rs the_sdf_character_reads_reach_its_band_and_its_probe \
    $'let _normal_read =\n            crate::sdf_collider::checked_reach(field, 1.0, self.ground_probe_epsilon)?;' \
    $'let _normal_read =\n            crate::sdf_collider::checked_reach(field, 1.0, 0.0)?;'
probe world_field_clearance_scale src/sdf_character.rs the_world_field_reports_clearances_and_limits_in_world_units \
    $'c.field.wall_clearance() * c.frame().scale_f32()' \
    $'c.field.wall_clearance()'
probe world_field_limit_scale src/sdf_character.rs the_world_field_reports_clearances_and_limits_in_world_units \
    $'c.field.step_limit(lx, ly, lz, ldx, ldy, ldz) * c.frame().scale_f32()' \
    $'c.field.step_limit(lx, ly, lz, ldx, ldy, ldz)'
probe world_field_nan_lost src/sdf_character.rs the_world_field_keeps_a_clearance_that_is_not_a_number \
    $'crate::sdf_collider::nan_min(acc, c.field.wall_clearance()' \
    $'crate::det_math::min(acc, c.field.wall_clearance()'
probe wind_reach src/sdf_wind_field.rs the_wind_the_water_and_the_erosion_read_within_their_ranges \
    $'let _distance_read = crate::sdf_collider::checked_reach(self.sdf, 1.0, reach)?;' \
    $'let _distance_read = crate::sdf_collider::checked_reach(self.sdf, 1.0, 0.0)?;'
probe water_reach src/sdf_sph.rs the_wind_the_water_and_the_erosion_read_within_their_ranges \
    $'crate::sdf_collider::checked_reach(self.boundary_sdf, 1.0, reach)' \
    $'crate::sdf_collider::checked_reach(self.boundary_sdf, 1.0, 0.0)'
probe erosion_distance_read_reach src/erosion.rs the_wind_the_water_and_the_erosion_read_within_their_ranges \
    $'let _distance_read = crate::sdf_collider::checked_reach(sdf, 1.0, reach)?;' \
    $'let _distance_read = crate::sdf_collider::checked_reach(sdf, 1.0, 0.0)?;'
probe erosion_normal_read_reach src/erosion.rs the_wind_the_water_and_the_erosion_read_within_their_ranges \
    $'let _normal_read = crate::sdf_collider::checked_reach(sdf, 1.0, reach)?;' \
    $'let _normal_read = crate::sdf_collider::checked_reach(sdf, 1.0, 0.0)?;'
probe adaptive_offset_reach src/sdf_adaptive.rs the_adaptive_normal_reads_within_its_offset \
    $'crate::sdf_collider::checked_reach_of(sdf, eps * sdf.scale_f32)?;' \
    $'crate::sdf_collider::checked_reach_of(sdf, 0.0)?;'

want=$(((99 + shares - 1 - share) / shares))
echo "MUT-COUNT|$run of $want (share $share of $shares, $seen mutants)"
[ "$seen" = 99 ] && [ "$run" = "$want" ] && [ "$run" -gt 0 ] || fail=1
exit "$fail"
