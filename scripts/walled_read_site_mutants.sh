#!/usr/bin/env bash
# Mutations of the per-read checks of the entries that read an SDF field
# outside the token-carrying paths (tests/analytic_walled_read_sites.rs).
# Each probe drops the check made right before one read (its refusal is
# turned into nothing) and runs the case whose walls are on only in the gap
# before that read, through scripts/mutant_probe.py (exact test name, base run
# first):
#
#   R01-R05  CharacterController::move_and_slide: the push-out's distance and
#            normal reads, the stair check's read, the ground probe's
#            distance and normal reads.
#   R06-R08  Rope::step_with_sdf: the start check, a particle's distance
#            read, its normal read.
#   R09-R11  sdf_force: compute_sdf_force's distance and normal reads, and
#            apply_sdf_force_fields writing a body before a later body's
#            read is refused.
#   R12-R13  AdaptiveSdfEvaluator::evaluate: the point read, the offset
#            reads of the high-res normal.
#   R14-R22  SdfCharacter: the resolution's distance, normal and last reads,
#            the sphere-world snap's distance and normal reads, the ground
#            probe's distance and normal reads, the sphere-world frame run in
#            place instead of on a copy, and WorldSdfField hiding the walls
#            of its colliders.
#   R23      FilmBed::from_sdf: a bisection read.
#   R24      decompose_sdf: a cell read of the voxel grid.
#   R25-R26  execute_batch_cpu: a query's distance and normal reads.
#   R27-R28  ErosionModifier::compute_exposure_from_normals: a point's
#            distance and normal reads.
#   R29-R30  sdf_fem_mesh: a corner read of `generate`, a lattice read of
#            `generate_marching_tets`.
#   R31      SdfWindField::sample: the distance read.
#   R32-R35  SphSolver::step and step_hashed: the boundary's distance and
#            normal reads.
#   R36      FluidBody::normal_world: the normal read.
#
# Prints one line per probe:
#
#   MUT|<name>|<test>|exit=<code>|<KILLED|SURVIVED|UNVIABLE|NOTHING|BAD_MUTATION|BASE_FAILED|NOT_RESTORED>
#
# and exits 0 only when every probe is KILLED and 36 lines were printed. Run
# from the repository root:
#
#   bash scripts/walled_read_site_mutants.sh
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
probe() { # name file test from to
    local name=$1 file=$2 test=$3 from=$4 to=$5
    python3 scripts/mutant_probe.py --file "$file" --from "$from" --to "$to" --base \
        -- --locked --profile ci-test --test analytic_walled_read_sites "$test" -- --exact \
        > "/tmp/mut-$name.log" 2>&1
    local rc=$?
    echo "MUT|$name|$test|exit=$rc|$(verdict "$rc")"
    count=$((count + 1))
    [ "$rc" = 0 ] || fail=1
}

probe R01_character_push_out src/character.rs a_character_push_out_read_is_checked_when_it_is_made \
    $'                let _distance_read = checked_sdf(sdf, i, threshold)?;' \
    $'                let _distance_read = checked_sdf(sdf, i, threshold).ok();'
probe R02_character_push_out_normal src/character.rs a_character_push_out_normal_read_is_checked_when_it_is_made \
    $'                    let _normal_read = checked_sdf(sdf, i, threshold)?;' \
    $'                    let _normal_read = checked_sdf(sdf, i, threshold).ok();'
probe R03_character_stair src/character.rs a_character_stair_check_read_is_checked_when_it_is_made \
    $'            let _distance_read = checked_sdf(sdf, i, radius)?;' \
    $'            let _distance_read = checked_sdf(sdf, i, radius).ok();'
probe R04_character_ground src/character.rs a_character_ground_probe_read_is_checked_when_it_is_made \
    $'            let _distance_read = checked_sdf(sdf, i, reach)?;' \
    $'            let _distance_read = checked_sdf(sdf, i, reach).ok();'
probe R05_character_ground_normal src/character.rs a_character_ground_probe_normal_read_is_checked_when_it_is_made \
    $'                let _normal_read = checked_sdf(sdf, i, reach)?;' \
    $'                let _normal_read = checked_sdf(sdf, i, reach).ok();'
probe R06_rope_start src/rope.rs a_rope_step_checks_its_colliders_before_it_moves \
    $'        if let Some(refusal) = crate::sdf_collider::colliders_reach_refusal(sdf_colliders, 0.0) {\n            return Err(refusal);\n        }\n        let substep_dt' \
    $'        if let Some(refusal) = crate::sdf_collider::colliders_reach_refusal(sdf_colliders, 0.0).filter(|_| false) {\n            return Err(refusal);\n        }\n        let substep_dt'
probe R07_rope_distance src/rope.rs a_rope_distance_read_is_checked_when_it_is_made \
    $'            for (k, sdf) in sdf_colliders.iter().enumerate() {\n                if !readable(sdf, k, refused, first) {' \
    $'            for (k, sdf) in sdf_colliders.iter().enumerate() {\n                if refused[k] {'
probe R08_rope_normal src/rope.rs a_rope_normal_read_is_checked_when_it_is_made \
    $'                if dist < 0.0 {\n                    if !readable(sdf, k, refused, first) {' \
    $'                if dist < 0.0 {\n                    if refused[k] {'
probe R09_sdf_force_distance src/sdf_force.rs an_sdf_force_distance_read_is_checked_when_it_is_made \
    $'    let _distance_read = crate::sdf_collider::checked_reach_of(sdf, 0.0)?;' \
    $'    let _distance_read = crate::sdf_collider::checked_reach_of(sdf, 0.0).ok();'
probe R10_sdf_force_normal src/sdf_force.rs an_sdf_force_normal_read_is_checked_when_it_is_made \
    $'    let _normal_read = crate::sdf_collider::checked_reach_of(sdf, 0.0)?;' \
    $'    let _normal_read = crate::sdf_collider::checked_reach_of(sdf, 0.0).ok();'
probe R11_sdf_force_written_per_body src/sdf_force.rs an_sdf_force_step_refused_at_a_later_body_writes_no_body \
    $'    let mut totals = Vec::with_capacity(bodies.len());\n    for (body_idx, body) in bodies.iter().enumerate() {\n        let mut total_force = Vec3Fix::ZERO;\n        if !body.is_static() {\n            for field in fields {\n                if !field.affects(body_idx) {\n                    continue;\n                }\n                if field.sdf_index >= sdf_colliders.len() {\n                    continue;\n                }\n\n                let sdf = &sdf_colliders[field.sdf_index];\n                total_force = total_force\n                    + compute_sdf_force(body, sdf, &field.force_type).map_err(|refusal| {\n                        crate::world_shape_query::WalledQueryRefusal {\n                            collider: field.sdf_index,\n                            refusal,\n                        }\n                    })?;\n            }\n        }\n        totals.push(total_force);\n' \
    $'    let mut totals = Vec::with_capacity(bodies.len());\n    for (body_idx, body) in bodies.iter_mut().enumerate() {\n        let mut total_force = Vec3Fix::ZERO;\n        if !body.is_static() {\n            for field in fields {\n                if !field.affects(body_idx) {\n                    continue;\n                }\n                if field.sdf_index >= sdf_colliders.len() {\n                    continue;\n                }\n\n                let sdf = &sdf_colliders[field.sdf_index];\n                total_force = total_force\n                    + compute_sdf_force(body, sdf, &field.force_type).map_err(|refusal| {\n                        crate::world_shape_query::WalledQueryRefusal {\n                            collider: field.sdf_index,\n                            refusal,\n                        }\n                    })?;\n            }\n        }\n        if !body.is_static() {\n            body.velocity = body.velocity + total_force * body.inv_mass * dt;\n        }\n        totals.push(total_force);\n'
probe R12_adaptive_point src/sdf_adaptive.rs an_adaptive_point_read_is_checked_when_it_is_made \
    $'        let _point_read = crate::sdf_collider::checked_reach_of(sdf, 0.0)?;' \
    $'        let _point_read = crate::sdf_collider::checked_reach_of(sdf, 0.0).ok();'
probe R13_adaptive_offset src/sdf_adaptive.rs an_adaptive_offset_read_is_checked_when_it_is_made \
    $'crate::sdf_collider::checked_reach_of(sdf, eps * sdf.scale_f32)?;' \
    $'crate::sdf_collider::checked_reach_of(sdf, eps * sdf.scale_f32).ok();'

probe R14_sdf_character_distance src/sdf_character.rs an_sdf_character_distance_read_is_checked_when_it_is_made \
    $'            let _distance_read = crate::sdf_collider::checked_reach(field, 1.0, reach)?;' \
    $'            let _distance_read = crate::sdf_collider::checked_reach(field, 1.0, reach).ok();'
probe R15_sdf_character_normal src/sdf_character.rs an_sdf_character_normal_read_is_checked_when_it_is_made \
    $'            let _normal_read = crate::sdf_collider::checked_reach(field, 1.0, reach)?;' \
    $'            let _normal_read = crate::sdf_collider::checked_reach(field, 1.0, reach).ok();'
probe R16_sdf_character_last src/sdf_character.rs an_sdf_character_last_read_is_checked_when_it_is_made \
    $'            let _last_read = crate::sdf_collider::checked_reach(field, 1.0, reach)?;' \
    $'            let _last_read = crate::sdf_collider::checked_reach(field, 1.0, reach).ok();'
probe R17_sdf_character_snap src/sdf_character.rs an_sdf_character_snap_read_is_checked_when_it_is_made \
    $'        let _distance_read = crate::sdf_collider::checked_reach(field, 1.0, band)?;' \
    $'        let _distance_read = crate::sdf_collider::checked_reach(field, 1.0, band).ok();'
probe R18_sdf_character_snap_normal src/sdf_character.rs an_sdf_character_snap_normal_read_is_checked_when_it_is_made \
    $'        let _normal_read = crate::sdf_collider::checked_reach(field, 1.0, band)?;' \
    $'        let _normal_read = crate::sdf_collider::checked_reach(field, 1.0, band).ok();'
probe R19_sdf_character_ground src/sdf_character.rs an_sdf_character_ground_read_is_checked_when_it_is_made \
    $'        let _distance_read =\n            crate::sdf_collider::checked_reach(field, 1.0, self.ground_probe_epsilon)?;' \
    $'        let _distance_read =\n            crate::sdf_collider::checked_reach(field, 1.0, self.ground_probe_epsilon).ok();'
probe R20_sdf_character_ground_normal src/sdf_character.rs an_sdf_character_ground_normal_read_is_checked_when_it_is_made \
    $'        let _normal_read =\n            crate::sdf_collider::checked_reach(field, 1.0, self.ground_probe_epsilon)?;' \
    $'        let _normal_read =\n            crate::sdf_collider::checked_reach(field, 1.0, self.ground_probe_epsilon).ok();'
probe R21_sdf_character_frame_in_place src/sdf_character.rs a_refused_sphere_world_frame_leaves_the_character_as_it_was \
    $'        let mut work = *self;\n        let outcome = work.step_on_sphere_in_place(field, center, dt, tangent_velocity)?;\n        *self = work;\n        Ok(outcome)' \
    $'        self.step_on_sphere_in_place(field, center, dt, tangent_velocity)'
probe R22_world_field_walls_hidden src/sdf_character.rs the_world_sdf_field_reports_the_walls_of_its_colliders \
    $'        self.colliders.iter().any(|c| c.field.walled())' \
    $'        self.colliders.is_empty() && self.colliders.iter().any(|c| c.field.walled())'
probe R23_film_bed src/water_film.rs a_film_bed_read_is_checked_when_it_is_made \
    $'                    let _point_read = crate::sdf_collider::checked_reach(field, 1.0, 0.0)\n                        .map_err(FilmBuildError::Walled)?;' \
    $'                    let _point_read = crate::sdf_collider::checked_reach(field, 1.0, 0.0)\n                        .map_err(FilmBuildError::Walled).ok();'
probe R24_decomposition_cell src/convex_decompose.rs a_decomposition_cell_read_is_checked_when_it_is_made \
    $'                    let _cell_read = crate::sdf_collider::checked_reach(sdf, 1.0, 0.0)?;' \
    $'                    let _cell_read = crate::sdf_collider::checked_reach(sdf, 1.0, 0.0).ok();'
probe R25_batch_distance src/gpu_sdf.rs a_batch_distance_read_is_checked_when_it_is_made \
    $'        let _distance_read = crate::sdf_collider::checked_reach(sdf, 1.0, reach)?;' \
    $'        let _distance_read = crate::sdf_collider::checked_reach(sdf, 1.0, reach).ok();'
probe R26_batch_normal src/gpu_sdf.rs a_batch_normal_read_is_checked_when_it_is_made \
    $'            let _normal_read = crate::sdf_collider::checked_reach(sdf, 1.0, reach)?;' \
    $'            let _normal_read = crate::sdf_collider::checked_reach(sdf, 1.0, reach).ok();'
probe R27_exposure_distance src/erosion.rs an_exposure_distance_read_is_checked_when_it_is_made \
    $'                    let _distance_read = crate::sdf_collider::checked_reach(sdf, 1.0, reach)?;' \
    $'                    let _distance_read = crate::sdf_collider::checked_reach(sdf, 1.0, reach).ok();'
probe R28_exposure_normal src/erosion.rs an_exposure_normal_read_is_checked_when_it_is_made \
    $'                        let _normal_read = crate::sdf_collider::checked_reach(sdf, 1.0, reach)?;' \
    $'                        let _normal_read = crate::sdf_collider::checked_reach(sdf, 1.0, reach).ok();'
probe R29_staircase_mesh_corner src/sdf_fem_mesh.rs a_staircase_mesh_corner_read_is_checked_when_it_is_made \
    $'                    let _corner_read = crate::sdf_collider::checked_reach(sdf, 1.0, 0.0)?;' \
    $'                    let _corner_read = crate::sdf_collider::checked_reach(sdf, 1.0, 0.0).ok();'
probe R30_conforming_mesh_lattice src/sdf_fem_mesh.rs a_conforming_mesh_lattice_read_is_checked_when_it_is_made \
    $'                    let _lattice_read = crate::sdf_collider::checked_reach(sdf, 1.0, cell)?;' \
    $'                    let _lattice_read = crate::sdf_collider::checked_reach(sdf, 1.0, cell).ok();'
probe R31_wind_sample src/sdf_wind_field.rs a_wind_sample_read_is_checked_when_it_is_made \
    $'        let _distance_read = crate::sdf_collider::checked_reach(self.sdf, 1.0, reach)?;' \
    $'        let _distance_read = crate::sdf_collider::checked_reach(self.sdf, 1.0, reach).ok();'

probe R32_sph_boundary src/sdf_sph.rs an_sph_boundary_read_is_checked_when_it_is_made \
    $'            // Boundary repulsion.\n            let _distance_read = self.checked_boundary()?;' \
    $'            // Boundary repulsion.\n            let _distance_read = self.checked_boundary().ok();'
probe R33_sph_boundary_normal src/sdf_sph.rs an_sph_boundary_normal_read_is_checked_when_it_is_made \
    $'            // Boundary repulsion.\n            let _distance_read = self.checked_boundary()?;\n            let d = self\n                .boundary_sdf\n                .distance(pi.position[0], pi.position[1], pi.position[2]);\n            if d < self.config.repel_range {\n                let _normal_read = self.checked_boundary()?;' \
    $'            // Boundary repulsion.\n            let _distance_read = self.checked_boundary()?;\n            let d = self\n                .boundary_sdf\n                .distance(pi.position[0], pi.position[1], pi.position[2]);\n            if d < self.config.repel_range {\n                let _normal_read = self.checked_boundary().ok();'
probe R34_sph_hashed_boundary src/sdf_sph.rs an_sph_hashed_boundary_read_is_checked_when_it_is_made \
    $'            });\n            let _distance_read = self.checked_boundary()?;' \
    $'            });\n            let _distance_read = self.checked_boundary().ok();'
probe R35_sph_hashed_boundary_normal src/sdf_sph.rs an_sph_hashed_boundary_normal_read_is_checked_when_it_is_made \
    $'            });\n            let _distance_read = self.checked_boundary()?;\n            let d = self\n                .boundary_sdf\n                .distance(pi.position[0], pi.position[1], pi.position[2]);\n            if d < self.config.repel_range {\n                let _normal_read = self.checked_boundary()?;' \
    $'            });\n            let _distance_read = self.checked_boundary()?;\n            let d = self\n                .boundary_sdf\n                .distance(pi.position[0], pi.position[1], pi.position[2]);\n            if d < self.config.repel_range {\n                let _normal_read = self.checked_boundary().ok();'
probe R36_fluid_solid_normal src/fluid_boundary_map.rs a_fluid_solid_normal_read_is_checked_when_it_is_made \
    $'        let _normal_read = crate::sdf_collider::checked_reach_of(&self.sdf, 0.0)?;' \
    $'        let _normal_read = crate::sdf_collider::checked_reach_of(&self.sdf, 0.0).ok();'

if [ "$count" != 36 ]; then
    echo "MUT-COUNT|$count of 36"
    fail=1
fi
exit "$fail"
