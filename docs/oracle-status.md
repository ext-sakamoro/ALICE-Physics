# ALICE-Physics Oracle Status

_Generated from `tests/*.rs` (no timestamp: the file changes only when its content does)._

## Summary

| Category | Count |
|----------|-------|
| 🟢 Not ignored (run by CI) | 7240 |
| 🔴 Red by design | 83 |
| ⏱ Gated (runtime / diagnostic / manual) | 61 |
| ⚪ Pending (bare `#[ignore]`) | 0 |
| **Total** | **7384** |

`Not ignored` means only that the test carries no `#[ignore]`: this report does not run it.
CI's `cargo test` is what says whether it passes.

## 🔴 Red by design (83)

Oracles kept red on purpose: the implementation is not there yet, and a companion test pins
today's behaviour so CI coverage is not lost. The fix is in `src/`; the expected value is never loosened.

- `a_ball_jointed_pendulum_keeps_its_length_and_does_not_gain_energy_under_tgs` (tgs_joints_static_colliders.rs) — known defect: AUD-A-P1A-001: the TGS ball joint lets the pendulum anchor drift more than the scheme explains: …
- `a_body_driven_round_a_pipe_keeps_every_centre_out_of_the_walls` (analytic_mpm2d_wall_corner.rs) — known defect: a particle's centre goes past the felt walls at the pipe's corners; measured 0.977 cells at Δx/2…
- `a_cantilever_under_its_own_weight_bends_by_the_timoshenko_tip_deflection_at_nu_0_3` (analytic_fem_cantilever_bending.rs) — known defect: P1 shear locking: the tip deflection of a cantilever under its own weight is 0.49 of the Timoshe…
- `a_cantilever_under_its_own_weight_bends_by_the_timoshenko_tip_deflection_at_nu_0_49` (analytic_fem_cantilever_bending.rs) — known defect: P1 shear and volumetric locking at ν 0.49: the tip deflection is 0.09 of the Timoshenko closed f…
- `a_car_braked_while_rolling_downhill_stays` (analytic_dynamic_vehicle_participant.rs) — known defect: vehicle locked wheels creep downhill
- `a_car_braked_while_rolling_downhill_stops_and_stays` (analytic_vehicle_dynamics.rs) — known defect: vehicle locked wheels creep downhill: 17 of 24 cases, up to 0.23 m in 2 s after the stop (slope …
- `a_chain_put_deeper_in_a_wall_than_a_substep_reaches_settles_at_the_minimum` (analytic_thick_chain_bend_step.rs) — known defect: thick-chain-walls-past-reach: a chain put deeper in a wall than a substep reaches is refused. Wi…
- `a_domino_falls_over_only_past_atan_w_over_h` (analytic_static_contact_response.rs) — known defect: under TGS the 9° domino on a static body and on an SDF floor rebounds above Housner's plastic bo…
- `a_face_one_cell_wide_is_still_a_face` (analytic_sdf_fem_mesh_flat_face.rs) — known defect: generate_marching_tets reduces the bottom of a one-cell-wide column to a single vertex (0.0125 ×…
- `a_flat_face_keeps_its_area_to_within_a_half_cell_chamfer` (analytic_sdf_fem_mesh_flat_face.rs) — known defect: generate_marching_tets chamfers a full cell ring off a flat face (a 0.2 m cube at 0.04 m cells k…
- `a_heavy_load_on_a_light_rope_holds_its_length` (analytic_rope_participant.rs) — known defect: rope:body 1:1000 stretches 5 % at frame 9 (reach 2.10 on 2.0); the chain's sweep does not conver…
- `a_locked_car_at_rest_holds_up_to_the_static_limit` (analytic_vehicle_dynamics.rs) — known defect: vehicle locked wheels creep downhill: 16 of 20 cases, from slope 0.8 on, 0.07 to 0.30 m in 2 s
- `a_thrown_block_comes_to_rest_level` (analytic_mpm2d_walls.rs) — known defect: AUD-A-S6W1-014: the rest height on a wall is not unique (a band of 0.5 Δx above the top in-wall …
- `a_world_with_a_cloth_rolls_back_exactly` (netcode_rollback_full_state.rs) — src gap: netcode-rollback-participant-state
- `a_world_with_a_participant_rolls_back_exactly` (netcode_rollback_full_state.rs) — src gap: netcode-rollback-participant-state
- `adaptive_toi_substeps_bounds_euclidean_travel_per_substep` (audit_ccd.rs) — known defect: AUD-A-S2W2-014: adaptive_toi_substeps sizes sub-steps from the L-infinity speed, so a body movin…
- `buoyancy_field_holds_a_body_at_its_equilibrium_depth` (analytic_external_force_substep.rs) — src gap: the buoyancy field is a frame-head impulse while gravity is per substep, so a floating body at equili…
- `capsule_bottom_does_not_sink_into_a_static_body_it_lands_on` (audit_character.rs) — known defect: AUD-A-S3W3-009: sweep_against_bodies casts a point-sphere from the capsule centre, so landing on…
- `capsule_plane_toi_behind_the_plane_uses_the_nearer_endpoint` (audit_ccd.rs) — known defect: AUD-A-S2W2-010: capsule_plane_toi always takes the endpoint with the smaller signed distance, co…
- `capsule_plane_toi_straddling_capsule_is_already_touching` (audit_ccd.rs) — known defect: AUD-A-S2W2-010: capsule_plane_toi judges only one endpoint sphere, so a capsule a=(0,-5,0) b=(0,…
- `conservative_advancement_does_not_give_up_on_a_shallow_approach` (audit_ccd.rs) — known defect: AUD-A-S2W2-013: conservative_advancement returns None after max_iterations without converging (i…
- `constant_force_follows_the_closed_form_trajectory` (analytic_external_force_substep.rs) — src gap: a frame-head force impulse adds ½ (F/m) dt t (s-1)/s to the position, which more substeps do not redu…
- `constant_force_position_does_not_depend_on_the_frame_length` (analytic_external_force_substep.rs) — src gap: with a frame-head force impulse the position error is set by the frame length dt, not the substep len…
- `constant_torque_spins_up_as_tau_t_over_i` (analytic_rotation_integration.rs) — src gap: add_torque is applied once at the frame head, so θ carries the splitting term ½ (τ/I) dt t (s − 1)/s …
- `contact_upload_keeps_slot_alignment_with_a_sensor_in_slot_zero` (audit_gpu_bridge.rs) — known defect: AUD-A-S2W3-003: send_contact_constraints doc says indices line up with contact_constraints slots…
- `contain_is_force_free_inside_as_documented` (audit_sdf_force.rs) — known defect: AUD-A-S4W1-009: SdfForceType::Contain doc says zero force inside; code returns -damping*velocity…
- `density_si_of_decimal_datasheet_values_is_exact` (audit_filament_db.rs) — known defect: AUD-A-S1W5-011: from_ratio floors, so density_si() of PLA is 1239.99999999999995 (raw lo=u64::MA…
- `dispatch_covers_every_query_with_the_shader_workgroup_size` (audit_gpu_sdf.rs) — known defect: AUD-A-S5W2-021: num_workgroups() divides by config.workgroup_size (documented as typically 64 or…
- `displacement_shorter_than_skin_width_is_not_discarded` (audit_character.rs) — known defect: AUD-A-S3W3-004: move_and_slide breaks out when |displacement| < skin_width before moving, so a 5…
- `dissimilar_bond_never_exceeds_the_weaker_partners_yield` (audit_bimaterial.rs) — known defect: AUD-A-S4W3-012: design question: a dissimilar bond (half the geometric mean of the yields) can e…
- `distant_static_body_removed_after_unrelated_bodies_slept_permanently_diverges` (world_snapshot_history_independence.rs) — known defect: remove_body resets every body's sleep state via a full IslandManager rebuild, permanently waking…
- `doc_exponent_5_is_also_inexpressible_at_hertz_pressures` (audit_rolling_contact.rs) — known defect: AUD-A-S4W2-008: m = 5 でも 3 GPa で N < 1 (f32::MAX の C でも 0 cycle)
- `doc_exponent_range_9_to_10_is_expressible_in_pa_f32` (audit_rolling_contact.rs) — known defect: AUD-A-S4W2-008: doc の m = 9-10 (高強度合金) は Pa / f32 では表せない (C = N0 s0^9 = 3.8e60 > f32::MAX、f32::M…
- `editing_the_public_triangles_keeps_queries_consistent` (audit_trimesh.rs) — known defect: AUD-A-S4W2-016: triangles は pub field だが BVH は構築時の AABB のまま。triangles[i] を書き換えると raycast / colli…
- `escape_index_above_the_24_bit_field_is_not_silently_truncated` (audit_bvh.rs) — known defect: AUD-A-S3W2-011: the escape index is stored in 24 bits and ESCAPE_NONE (u32::MAX) is masked to 0x…
- `feet_position_is_the_capsule_bottom` (audit_character.rs) — known defect: AUD-A-S3W3-003: feet_position doc says capsule bottom but returns the lower hemisphere centre (c…
- `held_for_long_with_sleep_on_it_stays_at_its_place` (analytic_holds.rs) — known defect: physics-hold-sleep-creep: the island sleeps while the spring is not at rest, and the sleeping bo…
- `hilbert_ten_is_past_the_breakdown_threshold_and_should_report_breakdown` (analytic_hilbert_breakdown_boundary.rs) — known defect: COV-NUM-080: gmres returns Ok(..) for a Hilbert system past the ~2^40 condition-number threshold…
- `hover_with_add_force_keeps_altitude_for_every_substep_count` (analytic_external_force_substep.rs) — src gap: add_force is a frame-head impulse while gravity is per substep, so a hovering body climbs n g dt^2 (s…
- `hover_with_force_field_keeps_altitude_for_every_substep_count` (analytic_external_force_substep.rs) — src gap: force fields are applied once at the head of the frame while gravity is per substep, so a field-held …
- `in_contact_is_false_on_the_frame_the_contact_ends` (audit_solver.rs) — known defect: AUD-A-S1W2-003: observe_body.in_contact is true on the frame of an End event (any contact event …
- `joint_solve_through_a_reference_bridge_matches_the_cpu_solve` (audit_solver.rs) — known defect: AUD-A-S1W2-006: solve_joints_with_bridge writes back positions only; the rotation corrections of…
- `max_queries_bounds_what_one_dispatch_covers` (audit_gpu_sdf.rs) — known defect: AUD-A-S5W2-009: GpuDispatchConfig::max_queries is documented as \"Maximum queries per dispatch\"…
- `optimize_does_not_restore_material_carved_by_disjoint_craters` (audit_sdf_destruction.rs) — known defect: AUD-A-S5W3-009: optimize() is documented as removing shapes fully contained by newer ones, but d…
- `origin_y_offsets_the_surface` (audit_heightfield.rs) — known defect: AUD-A-S4W3-006: origin.y is never read (sample_height / signed_distance / aabb use the stored he…
- `pipeline_colliding_metric_names_do_not_corrupt_each_other` (audit_pipeline.rs) — known defect: AUD-A-S5W3-016: two metrics whose hashes agree modulo SLOTS share one slot: the second metric's …
- `puck_pure_shear_above_s_is_inter_fibre_not_fibre_tension` (audit_laminate_failure.rs) — known defect: AUD-A-S4W2-005: sigma1 = 0, sigma2 = -50, tau = 75 (> S) の puck が FibreTension を返す (Hashin の fib…
- `recommended_fillet_unreachable_target_not_silently_returned` (audit_fillet_stress.rs) — known defect: AUD-A-S1W5-005: recommended_fillet_radius_mm returns d/2 (K_t=1.2297 > target 1.2 at D/d = 2) fo…
- `remove_body_keeps_the_contact_history_of_the_survivors` (audit_solver.rs) — known defect: AUD-A-S1W2-004: remove_body does not remap the event pair history; the surviving pair re-reports…
- `restore_rejects_a_snapshot_whose_buffer_no_longer_matches_its_checksum` (audit_fluid_netcode.rs) — known defect: AUD-A-S5W2-014: restore() does not check the snapshot checksum, so a snapshot whose buffer was a…
- `result_velocity_has_no_component_into_the_wall_after_a_head_on_slide` (audit_character.rs) — known defect: AUD-A-S3W3-005: MoveResult.velocity doc says velocity after sliding but move_and_slide always re…
- `rigid_half_turn_in_an_even_number_of_increments_is_stress_free` (audit_c_linear_elastic_fem.rs) — known defect: AUD-A-S34-030: `solve_corotational` applies a rigid 180 degree rotation in an even number of inc…
- `rotation_error_magnitude_equals_the_angle_for_a_quarter_turn` (audit_motor.rs) — known defect: AUD-A-S5W2-002: the in-code comment calls the position error \"axis-angle\" but the controller u…
- `self_contact_leaves_no_free_edge_pair_inside_the_thickness_over_the_ensemble` (analytic_self_contact.rs) — known defect: AUD-A-S6W1-013: with the frame-end separation one free edge pair ends inside the thickness on 1 …
- `self_contact_leaves_no_free_edge_pair_inside_the_thickness_over_the_wide_ensemble` (analytic_self_contact.rs) — known defect: AUD-A-S6W1-013: 3 of 110 starts end with free edge pairs inside the thickness (4 pairs in all); …
- `separation_distance_matches_closed_form_diagonal_equal_radius` (analytic_gjk_separation_distance.rs) — src gap: fixed-iteration GJK converges inexactly for a diagonal separation even at equal radii (dist=5 r1=1 r2…
- `separation_distance_matches_closed_form_off_axis_unequal_radius` (analytic_gjk_separation_distance.rs) — src gap: fixed-iteration GJK converges inexactly for unequal-radius separated spheres along a non-x axis (dist…
- `slot_merge_keeps_the_gauge_when_the_other_slot_never_wrote_one` (audit_pipeline.rs) — known defect: AUD-A-S5W3-015: MetricSlot::merge overwrites the gauge with the other slot's value whenever that…
- `snapshot_restore_is_bit_identical_with_participants_in_parallel` (world_participant_conformance.rs) — src gap: step_parallel stores batch bookkeeping in the snapshot that step does not (single pipeline, separate …
- `speculative_contact_reports_coincident_overlapping_spheres` (audit_ccd.rs) — known defect: AUD-A-S2W2-009: speculative_contact returns None for coincident centres (dist == 0 guard) althou…
- `sphere_capsule_toi_sliding_approach_hits_at_the_right_time` (audit_ccd.rs) — known defect: AUD-A-S2W2-011: sphere_capsule_toi freezes the closest axis point at the start position (treats …
- `spring_by_add_force_holds_its_static_extension` (analytic_external_force_substep.rs) — src gap: a spring force applied by add_force is a frame-head impulse, so the static extension m g / k is not h…
- `stair_step_with_a_short_capsule_does_not_lower_the_character` (audit_character.rs) — known defect: AUD-A-S3W3-019: the stair snap-down ray is cast against the character's own previous feet plane …
- `static_body_grounds_within_probe_of_the_capsule_bottom_like_an_sdf_floor` (audit_character.rs) — known defect: AUD-A-S3W3-006: detect_ground body branch rays from the hemisphere centre against a sphere of ra…
- `static_failure_at_ultimate_strength_is_one_cycle` (audit_fatigue.rs) — known defect: AUD-A-S4W2-006: ultimate_tensile_mpa は寿命計算で一切使われない。PLA 曲線で S = UTS の寿命は N_e (0.3)^5 = 2430 cycle…
- `step_height_limit_blocks_obstacles_taller_than_step_height` (audit_character.rs) — known defect: AUD-A-S3W3-008: stair step check samples only the capsule centre at test_pos so step_height = 0.…
- `streamline_tracing_is_scale_covariant` (audit_flow_viz.rs) — known defect: AUD-A-S4W1-006: influence radius hard-coded to 1.0; uniform flow with 2.5 m particle spacing yie…
- `stress_map_is_covariant_under_uniform_scaling_of_the_scene` (audit_heatmap.rs) — known defect: AUD-A-S5W3-006: the stress kernel radius is a hard-coded 2.0 world units (not in HeatmapConfig),…
- `sub_unit_objects_keep_the_broad_phase_selective` (audit_bvh.rs) — known defect: AUD-A-S3W2-013: node boxes are quantised to whole world units (floor/ceil to i32), so a scene wh…
- `submerged_cube_feels_the_archimedes_force` (analytic_fluid_pbf_density.rs) — known defect: a cube of boundary particles in place of fluid is pushed up by 1.535 rho_0 g V (measured, s = 0.…
- `tail_add_then_remove_does_not_converge_with_dynamic_tree` (world_snapshot_history_independence.rs) — known defect: DynamicTree's remove_body frees the persistent tree node without shrinking its backing array (co…
- `the_answer_does_not_depend_on_the_increment_count` (analytic_corotational.rs) — the red is correct: bit-identical displacements across increment counts need an exact fixed point of the frame…
- `the_cube_two_kernel_radii_above_the_floor_is_within_five_percent_of_archimedes` (analytic_fluid_sdf_body.rs) — known defect: placement dependence, 0.932 measured; F_y / (rho_0 g V) of the cube 2 h up is about 7 % low at t…
- `the_floating_height_at_spacing_0_025_follows_archimedes_at_density_500` (analytic_fluid_resident.rs) — src gap: the floating height sits about 1.3 cm low at every spacing, past half a spacing at 0.025 m; one 4 s r…
- `the_floating_height_at_spacing_0_025_follows_archimedes_at_density_750` (analytic_fluid_resident.rs) — src gap: the floating height sits about 1.3 cm low at every spacing, past half a spacing at 0.025 m; one 4 s r…
- `the_full_step_keeps_the_edge_edge_violations_at_the_recorded_baseline` (analytic_self_contact.rs) — known defect: AUD-A-S6W1-013: start 0 of the free-pair ensemble below reads 6 free pairs inside the thickness;…
- `the_particle_pair_minimum_is_attained_by_two_pinned_vertices` (analytic_self_contact.rs) — known defect: AUD-A-S6W1-013: start 0 of the free-pair ensemble below; with the new transcendentals a free ver…
- `the_reattachment_length_matches_gartling` (armaly_backward_step.rs) — src gap: measured 2026-10-02 on this scene (ny = 8, default SemiLagrangian, L = 16 so nx = 128 is a power of t…
- `the_undamped_pendulum_keeps_its_amplitude` (indep_tgs_pendulum_static_plane.rs) — src gap: joint projection loses swing energy at first order in h (amplitude 0.6 to 0.517 in 12 s at 4 substeps…
- `to_f64_is_relatively_accurate_for_small_negative_values` (audit_math.rs) — known defect: AUD-A-S1W5-025: Fix128::to_f64 computes hi + lo/2^64 in f64, so a small negative value loses its…
- `values_that_fill_the_window_are_not_anomalous_when_mad_is_zero` (audit_anomaly.rs) — known defect: AUD-A-S4W1-013: MAD = 0 branch flags 10.5 (40 of 100 window samples) as anomalous with score +in…
- `vec3_normalize_small_nonzero_vectors` (audit_math.rs) — known defect: AUD-A-S1W5-022: Vec3Fix::normalize / try_normalize / normalize_with_length treat any vector with…
- `world_hover_holds_altitude` (analytic_rotor.rs) — src gap: frame 先頭の外力 impulse と substep 重力の splitting (world 側に substep 内で外力を掛ける経路が無い)

## 📌 Pins: tests that turn red when a known defect is fixed (1)

Tests marked `// PIN: <defect id>` assert today's defective behaviour on purpose. Fixing the
defect makes them red; update them in the same change, after checking that the new behaviour
is the intended one.

| Defect | Pin test | Defect test |
|--------|----------|-------------|
| AUD-A-S34-030 | `rigid_half_turn_in_two_increments_is_currently_refused_as_inverted` (audit_c_linear_elastic_fem.rs) | `rigid_half_turn_in_an_even_number_of_increments_is_stress_free` (audit_c_linear_elastic_fem.rs) |

## 🌐 Root cause outside this repository (0)

Known defects whose reason says `root: external <crate> <version>`: the fix belongs in that
dependency. When Cargo.lock resolves a different version, re-check whether the defect
remains.

- (none)

## ⚠️ Known defects without an id (18)

A known-defect reason should start with `AUD-…` so pins, external causes and
`scripts/audit_refs.py` can refer to it.

- `a_car_braked_while_rolling_downhill_stays` (analytic_dynamic_vehicle_participant.rs) — known defect: vehicle locked wheels creep downhill
- `a_cantilever_under_its_own_weight_bends_by_the_timoshenko_tip_deflection_at_nu_0_3` (analytic_fem_cantilever_bending.rs) — known defect: P1 shear locking: the tip deflection of a cantilever under its own weight is 0.49 of the Timoshe…
- `a_cantilever_under_its_own_weight_bends_by_the_timoshenko_tip_deflection_at_nu_0_49` (analytic_fem_cantilever_bending.rs) — known defect: P1 shear and volumetric locking at ν 0.49: the tip deflection is 0.09 of the Timoshenko closed f…
- `submerged_cube_feels_the_archimedes_force` (analytic_fluid_pbf_density.rs) — known defect: a cube of boundary particles in place of fluid is pushed up by 1.535 rho_0 g V (measured, s = 0.…
- `the_cube_two_kernel_radii_above_the_floor_is_within_five_percent_of_archimedes` (analytic_fluid_sdf_body.rs) — known defect: placement dependence, 0.932 measured; F_y / (rho_0 g V) of the cube 2 h up is about 7 % low at t…
- `hilbert_ten_is_past_the_breakdown_threshold_and_should_report_breakdown` (analytic_hilbert_breakdown_boundary.rs) — known defect: COV-NUM-080: gmres returns Ok(..) for a Hilbert system past the ~2^40 condition-number threshold…
- `held_for_long_with_sleep_on_it_stays_at_its_place` (analytic_holds.rs) — known defect: physics-hold-sleep-creep: the island sleeps while the spring is not at rest, and the sleeping bo…
- `a_body_driven_round_a_pipe_keeps_every_centre_out_of_the_walls` (analytic_mpm2d_wall_corner.rs) — known defect: a particle's centre goes past the felt walls at the pipe's corners; measured 0.977 cells at Δx/2…
- `a_heavy_load_on_a_light_rope_holds_its_length` (analytic_rope_participant.rs) — known defect: rope:body 1:1000 stretches 5 % at frame 9 (reach 2.10 on 2.0); the chain's sweep does not conver…
- `a_face_one_cell_wide_is_still_a_face` (analytic_sdf_fem_mesh_flat_face.rs) — known defect: generate_marching_tets reduces the bottom of a one-cell-wide column to a single vertex (0.0125 ×…
- `a_flat_face_keeps_its_area_to_within_a_half_cell_chamfer` (analytic_sdf_fem_mesh_flat_face.rs) — known defect: generate_marching_tets chamfers a full cell ring off a flat face (a 0.2 m cube at 0.04 m cells k…
- `a_domino_falls_over_only_past_atan_w_over_h` (analytic_static_contact_response.rs) — known defect: under TGS the 9° domino on a static body and on an SDF floor rebounds above Housner's plastic bo…
- `a_chain_put_deeper_in_a_wall_than_a_substep_reaches_settles_at_the_minimum` (analytic_thick_chain_bend_step.rs) — known defect: thick-chain-walls-past-reach: a chain put deeper in a wall than a substep reaches is refused. Wi…
- `a_car_braked_while_rolling_downhill_stops_and_stays` (analytic_vehicle_dynamics.rs) — known defect: vehicle locked wheels creep downhill: 17 of 24 cases, up to 0.23 m in 2 s after the stop (slope …
- `a_locked_car_at_rest_holds_up_to_the_static_limit` (analytic_vehicle_dynamics.rs) — known defect: vehicle locked wheels creep downhill: 16 of 20 cases, from slope 0.8 on, 0.07 to 0.30 m in 2 s
- `a_ball_jointed_pendulum_keeps_its_length_and_does_not_gain_energy_under_tgs` (tgs_joints_static_colliders.rs) — known defect: AUD-A-P1A-001: the TGS ball joint lets the pendulum anchor drift more than the scheme explains: …
- `distant_static_body_removed_after_unrelated_bodies_slept_permanently_diverges` (world_snapshot_history_independence.rs) — known defect: remove_body resets every body's sleep state via a full IslandManager rebuild, permanently waking…
- `tail_add_then_remove_does_not_converge_with_dynamic_tree` (world_snapshot_history_independence.rs) — known defect: DynamicTree's remove_body frees the persistent tree node without shrinking its backing array (co…

## ⏱ Gated (61)

Correct tests that are too slow for every push, or that print a measurement table.
Run them with `python3 scripts/run_ignored.py` or `cargo test --release -- --ignored`.

- `a_ball_is_cradled_in_the_hole_of_a_torus` (indep_shaped_sphere_rest_heights.rs) — known limitation: a torus collides as its convex hull, a ball cannot enter the hole (rests at rho + r = 1.3, w…
- `a_body_driven_round_a_pipe_keeps_out_of_its_corners` (analytic_mpm2d_wall_corner.rs) — runtime: 900 frames of a 480-particle body, about 1 min in release; measured 0.445 cells at most (spread over …
- `a_body_driven_round_a_pipe_keeps_out_of_its_corners_at_half_the_cell` (analytic_mpm2d_wall_corner.rs) — runtime: 900 frames of a 1,920-particle body, about 4 min in release; measured 0.804 cells at most (spread 0.8…
- `a_body_driven_round_a_pipe_keeps_out_of_its_corners_with_the_walls_half_a_cell_back` (analytic_mpm2d_wall_corner.rs) — runtime: 900 frames of a 480-particle body, about 1 min in release; measured 0.910 cells at most (spread 0.910…
- `a_body_driven_round_a_pipe_keeps_out_of_its_corners_with_the_walls_half_a_cell_back_at_half_the_cell` (analytic_mpm2d_wall_corner.rs) — runtime: 900 frames of a 1,920-particle body, about 4 min in release; measured 0.977 cells at most (spread 0.9…
- `a_body_driven_round_a_pipe_keeps_out_of_its_corners_with_the_walls_two_cells_back` (analytic_mpm2d_wall_corner.rs) — runtime: 900 frames of a 480-particle body, about 1 min in release; measured 0.536 cells at most (spread 0.536…
- `a_body_driven_round_a_pipe_keeps_out_of_its_corners_with_the_walls_two_cells_back_at_half_the_cell` (analytic_mpm2d_wall_corner.rs) — runtime: 900 frames of a 1,920-particle body, about 4 min in release; measured 0.706 cells at most (spread 0.5…
- `a_hot_crowded_sheet_holds_its_energy_for_a_long_time` (analytic_atom_box_participant.rs) — runtime only: 2.56 million steps of 25 atoms, weekly
- `adaptive_cubic_beats_uniform_per_node` (analytic_adaptive_refinement_high_order.rs) — runtime: about 40 s in release (P3 reference at two uniform passes, a uniform coarse solve and a six-round ada…
- `adaptive_quadratic_beats_uniform_per_node` (analytic_adaptive_refinement_high_order.rs) — runtime: about 2 s in release, measured 2026-10-03 (P2 reference at two uniform passes, a uniform coarse solve…
- `amplification_growth_is_problem_size_or_element_shape` (mesh_to_fem_stress.rs) — diagnostic: run when the amplification threshold is in question
- `bottleneck_specific_flow_matches_experiments_in_order_of_magnitude` (analytic_crowd_force.rs) — runtime: about 30 s in release (2 widths, 40 pedestrians, up to 15000 Fix128 steps each); run by run_ignored.p…
- `cantilever_order_estimates_agree` (analytic_fem_convergence.rs) — 12,800 tets at cell 0.25 (about 1 s in release, measured 2026-10-03); run with --release, see the doc comment
- `cantilever_without_preconditioner` (analytic_fem_convergence.rs) — 12,800 tets at cell 0.25 (about 1 s in release, measured 2026-10-03); the A/B partner of the test above
- `cavity_gap_to_ghia_shrinks_with_resolution` (analytic_cfd_wall_bc.rs) — resolution sweep: three cavity runs to t = 30, minutes in a debug build
- `cavity_size_sweep` (mesh_quality.rs) — diagnostic: the table behind a_cavity_narrower_than_a_cell_leaves_no_trace
- `cavity_trace_by_size` (mesh_quality.rs) — diagnostic: the evidence table for what each cavity size leaves behind
- `channel_error_is_second_order_in_the_cell_size` (analytic_cfd_flow_bc.rs) — runtime only: 43k steps across three resolutions, release-only; the accuracy it asks for is reached, see the d…
- `chatter_table_of_a_resting_column` (analytic_fluid_chatter.rs) — runtime: 11 variants x 900 frames, tens of minutes; run with --ignored
- `diagnose_arm_a_scene_defaults` (analytic_fluid_dam_break.rs) — runtime: diagnosis arm a, n = 22, tens of minutes
- `diagnose_arm_b_iterations_x4` (analytic_fluid_dam_break.rs) — runtime: diagnosis arm b, n = 22, iterations x 4, about two hours
- `diagnose_arm_c_substeps_x2` (analytic_fluid_dam_break.rs) — runtime: diagnosis arm c, n = 22, substeps x 2, about two hours
- `diagnose_startup_n11` (analytic_fluid_dam_break.rs) — runtime: start-up diagnosis at n = 11, minutes
- `diagnose_startup_n22` (analytic_fluid_dam_break.rs) — runtime: start-up diagnosis at n = 22, tens of minutes
- `diagnostic_added_mass_one` (analytic_fluid_resident.rs) — manual: measurement probe, run with F_S and F_RHO set, --ignored --nocapture
- `diagnostic_settle_one` (analytic_fluid_resident.rs) — manual: diagnostic, one floating-box run at the spacing F_S and density F_RHO
- `diagnostic_settle_trace` (analytic_fluid_resident.rs) — manual: diagnostic, prints a floating-box trace
- `diagnostic_static_buoyancy_ratio` (analytic_fluid_resident.rs) — manual: measurement probe, run with F_S and F_D set, --ignored --nocapture
- `diagnostic_water_side_angular_identity` (analytic_fluid_resident.rs) — diagnostic: prints the water-side angular identity per frame
- `duct_profile_develops_toward_the_parabola` (analytic_cfd_flow_bc.rs) — runtime only: 4096 steps on 24x16 cells with 200 GS sweeps, release-only; the accuracy it asks for is reached,…
- `finest_level_residual_floor_by_preconditioner` (analytic_fem_convergence.rs) — 4 solves at 12,800 tets (about 45 s in release, measured 2026-10-03); the stopping-rule diagnostic
- `full_snapshot_size_and_time` (netcode_rollback_full_state.rs) — measurement: full world snapshot size and time for rollback
- `gs_control_rates` (analytic_multigrid.rs) — diagnostic: GS control rates for oracle 2
- `gs_satisfies_exact_solution_oracle` (analytic_multigrid.rs) — diagnostic: oracle validity against the existing GS
- `hammering_one_place_for_long_leaves_the_gas_running` (analytic_gas_tube_participant.rs) — runtime only: 64 cells for 360 frames in four gases, more than a minute
- `iterations_to_same_precision` (analytic_multigrid.rs) — diagnostic: cycles vs GS iterations to the same precision (use --release)
- `maccormack_converges_and_the_schemes_bracket_the_limit_at_ny_8_16_32` (armaly_backward_step.rs) — manual: about 4 h in release (ny = 8 / 16 / 32, both schemes, each to t_settle), longer than the 180-min ignor…
- `measure_the_late_orbit_of_the_held_body` (analytic_sleep_spring_creep.rs) — a measurement, not a check
- `measure_when_the_held_body_reaches_its_fixed_point_and_sleeps` (analytic_sleep_spring_creep.rs) — a measurement, not a check
- `mg_rate_report` (analytic_multigrid.rs) — diagnostic: multigrid rates used to fix the thresholds
- `moved_slowly_a_conforming_chains_push_works_what_its_shares_take_over_25_mm` (analytic_thick_chain_entry.rs) — runtime: about 5 min at opt-level 2, measured 2026-11-19 (100 moves of 0.25 mm, each brought to rest); the 10-…
- `moved_slowly_the_push_works_no_less_than_the_links_take_and_the_loss_goes_with_the_links_length` (analytic_thick_chain_entry.rs) — runtime: about 43 s at opt-level 2, measured 2026-11-19 (two chains moved through 100 rests each); run by the …
- `p2_error_decreases_with_refinement_at_better_than_second_order` (analytic_hyperelastic_mms_order.rs) — runtime: about 5 s in release, about 60 s in debug (P2 n = 2, 3, 4 with a Fix128 Newton solve each); run by ru…
- `p3_separates_from_p2_at_large_amplitude` (analytic_hyperelastic_mms_order.rs) — runtime: about 35 s in release (P3 n = 3 at A = 0.08 with the Newton-Krylov step, plus P2 n = 3); run by run_i…
- `p3_separates_from_p2_in_order_and_in_error` (analytic_hyperelastic_mms_order.rs) — runtime: about 30 s in release (P3 n = 2 and 3 plus P2 n = 3, Fix128 Newton on 20-node elements); run by run_i…
- `probe_added_mass_sweep` (analytic_fluid_resident.rs) — manual: measurement probe, twelve 10 s runs, run with --ignored --nocapture
- `pushed_slowly_no_chain_is_fed_below_the_push_of_its_squeeze_energy` (analytic_thick_chain_entry.rs) — runtime: about 45 s at opt-level 2, measured 2026-11-19 (nine pushes of 15 s each, up to 80 links); run by the…
- `reattachment_lengthens_under_grid_refinement` (armaly_backward_step.rs) — runtime only: 256x16 cells for 8192 steps, release-only (about 190 s, measured 2026-10-03); the measured value…
- `reservoir_height_follows_the_measured_dam_break_and_converges` (analytic_fluid_dam_break.rs) — runtime: two resolutions of a 3D dam break (about 5k and 40k particles), run on the weekly ignored job
- `the_cube_lying_on_the_floor_carries_only_the_column_above_it_over_900_frames` (analytic_fluid_sdf_body.rs) — runtime: about 20 min on the slowest test runner, measured 2026-11-18; the 120-frame test above runs every tim…
- `the_cube_two_kernel_radii_above_the_floor_reaches_its_stored_state_over_840_frames` (analytic_fluid_sdf_body.rs) — runtime: about 20 min on the slowest test runner, measured 2026-11-18; the stored-state tests above run every …
- `the_example_writes_the_stored_state_again` (analytic_fluid_newton_fixture.rs) — runtime: about 3.5 min in release (124 frames of 3008 particles); run by run_ignored.py
- `the_flat_face_lets_the_body_in_no_deeper_than_before` (analytic_mpm2d_wall_corner.rs) — runtime: 0.6 s of a pressed block at Δx and Δx/2, about 1 min in release
- `the_floating_height_follows_archimedes_over_density_and_spacing` (analytic_fluid_resident.rs) — runtime: four 4 s floating-box runs, about 12 minutes at the ci-test profile
- `the_lattice_shifted_along_the_diagonal_reaches_its_stored_state_over_840_frames` (analytic_fluid_sdf_body.rs) — runtime: about 20 min on the slowest test runner, as the unshifted run; run by the weekly job
- `the_lattice_shifted_in_x_reaches_its_stored_state_over_840_frames` (analytic_fluid_sdf_body.rs) — runtime: about 20 min on the slowest test runner, as the unshifted run; run by the weekly job
- `the_lattice_shifted_in_y_reaches_its_stored_state_over_840_frames` (analytic_fluid_sdf_body.rs) — runtime: about 20 min on the slowest test runner, as the unshifted run; run by the weekly job
- `the_two_schemes_bracket_the_reattachment_length_at_ny_8_and_16` (armaly_backward_step.rs) — runtime: about 30 min in release (ny = 8 and 16, both advection schemes, each to t_settle at Courant 0.75); ru…
- `tolerance_floor_rises_as_the_mesh_refines` (analytic_fem_convergence.rs) — 4 solves (finest level 12,800 tets, about 1 s in release, measured 2026-10-03); the tolerance-floor measuremen…
- `tolerance_measurement` (analytic_step_multigrid.rs) — diagnostic: the measurements the two tolerances above are fixed from
- `x_1_time_trace` (armaly_backward_step.rs) — diagnostic: x_1(t) trace for one resolution and scheme, settings from ARM_NY / ARM_SCHEME / ARM_DT_RECIP / ARM…

## 🟢 Not ignored (7240)

Per-file counts (the test names are in `tests/`):

| File | Tests |
|------|-------|
| `integration_physics.rs` | 75 |
| `analytic_water_film.rs` | 59 |
| `world_participant_conformance.rs` | 52 |
| `analytic_walled_field_entries.rs` | 51 |
| `audit_joint.rs` | 48 |
| `audit_solver.rs` | 42 |
| `audit_trimesh.rs` | 41 |
| `engineering_oracles_fluid.rs` | 40 |
| `analytic_coordinate_range.rs` | 39 |
| `analytic_maxwell_fdtd.rs` | 38 |
| `analytic_raycast_wiring.rs` | 37 |
| `analytic_world_api.rs` | 37 |
| `analytic_world_participant_wiring.rs` | 37 |
| `analytic_shape_raycast.rs` | 36 |
| `analytic_walled_read_sites.rs` | 36 |
| `analytic_walled_read_sweep.rs` | 36 |
| `analytic_sdf_character_up_axis.rs` | 35 |
| `audit_coupled_iteration.rs` | 35 |
| `audit_math.rs` | 34 |
| `engineering_oracles_solid.rs` | 34 |
| `analytic_smoke_plume.rs` | 33 |
| `audit_query.rs` | 33 |
| `secondary_chain_oracle.rs` | 33 |
| `audit_raycast.rs` | 32 |
| `analytic_vehicle_dynamics.rs` | 31 |
| `analytic_world_character.rs` | 31 |
| `audit_motor.rs` | 31 |
| `audit_joint_extra.rs` | 30 |
| `analytic_world_shape_query.rs` | 29 |
| `audit_cfd_solver_rans.rs` | 29 |
| `analytic_crowd_force.rs` | 28 |
| `analytic_river_land.rs` | 28 |
| `audit_cfd_solver.rs` | 28 |
| `audit_heightfield.rs` | 28 |
| `analytic_nbody.rs` | 27 |
| `analytic_static_collider.rs` | 27 |
| `analytic_world_step_ccd.rs` | 27 |
| `audit_force.rs` | 27 |
| `determinism_law_outputs.rs` | 27 |
| `engineering_oracles_misc.rs` | 27 |
| `analytic_euler_fv.rs` | 26 |
| `analytic_maxwell_wiring.rs` | 26 |
| `analytic_particle_wiring.rs` | 26 |
| `analytic_soft_block.rs` | 26 |
| `audit_collider.rs` | 26 |
| `analytic_character_wiring.rs` | 25 |
| `analytic_dynamic_vehicle_participant.rs` | 25 |
| `analytic_p2g.rs` | 25 |
| `analytic_plastic_dissipation.rs` | 25 |
| `analytic_query_wiring.rs` | 25 |
| `analytic_self_contact.rs` | 25 |
| `analytic_water_spray.rs` | 25 |
| `audit_character.rs` | 25 |
| `audit_linear_elastic_fem.rs` | 25 |
| `analytic_compound_wiring.rs` | 24 |
| `analytic_physics2d_pairs.rs` | 24 |
| `analytic_split_resident.rs` | 24 |
| `analytic_transient_thermal_wiring.rs` | 24 |
| `analytic_bimetal_strip.rs` | 23 |
| `analytic_compound.rs` | 23 |
| `analytic_convex_contact.rs` | 23 |
| `analytic_kepler.rs` | 23 |
| `analytic_pair_potential.rs` | 23 |
| `audit_fluid_netcode.rs` | 23 |
| `audit_pipeline.rs` | 23 |
| `audit_torus.rs` | 23 |
| `input_log.rs` | 23 |
| `analytic_mpm2d.rs` | 22 |
| `analytic_reactions.rs` | 22 |
| `analytic_world_sweeps.rs` | 22 |
| `audit_thin_wall.rs` | 22 |
| `determinism_semantic.rs` | 22 |
| `physics_semantics_id.rs` | 22 |
| `analytic_adaptive_refinement.rs` | 21 |
| `analytic_buoyancy_zone_participant.rs` | 21 |
| `analytic_corotational.rs` | 21 |
| `analytic_multiphase_wiring.rs` | 21 |
| `analytic_nbody_participant.rs` | 21 |
| `analytic_neural_wiring.rs` | 21 |
| `analytic_rope_wiring.rs` | 21 |
| `audit_coupled_field.rs` | 21 |
| `audit_multiphase.rs` | 21 |
| `audit_neural.rs` | 21 |
| `audit_privacy.rs` | 21 |
| `audit_sketch.rs` | 21 |
| `analytic_buoyancy_zone_wiring.rs` | 20 |
| `analytic_coupling_medium.rs` | 20 |
| `analytic_fluid_netcode_wiring.rs` | 20 |
| `analytic_joint_extra_wiring.rs` | 20 |
| `analytic_linear_solver.rs` | 20 |
| `analytic_melting_box.rs` | 20 |
| `analytic_mpm2d_walls.rs` | 20 |
| `analytic_wave_ship_wiring.rs` | 20 |
| `audit_print_pipeline_solver.rs` | 20 |
| `audit_sdf_destruction.rs` | 20 |
| `audit_wave_ship.rs` | 20 |
| `analytic_compressible_wiring.rs` | 19 |
| `analytic_debug_render_wiring.rs` | 19 |
| `analytic_elastoplastic_fem.rs` | 19 |
| `analytic_gas_tube_participant.rs` | 19 |
| `analytic_heatmap_wiring.rs` | 19 |
| `analytic_holds.rs` | 19 |
| `analytic_joint_wiring.rs` | 19 |
| `analytic_laminate_wiring.rs` | 19 |
| `analytic_prestressed_wiring.rs` | 19 |
| `analytic_rolling_contact_wiring.rs` | 19 |
| `analytic_tgs_wiring.rs` | 19 |
| `analytic_walled_step_refusal.rs` | 19 |
| `audit_anisotropic.rs` | 19 |
| `audit_anomaly.rs` | 19 |
| `audit_bvh.rs` | 19 |
| `audit_cloth_fluid.rs` | 19 |
| `audit_cone.rs` | 19 |
| `audit_sim_modifier.rs` | 19 |
| `participant_crowd_md.rs` | 19 |
| `analytic_filament_db_wiring.rs` | 18 |
| `analytic_flip.rs` | 18 |
| `analytic_hyperelastic_wiring.rs` | 18 |
| `analytic_sdf_force_wiring.rs` | 18 |
| `analytic_spherical_terrain.rs` | 18 |
| `analytic_thin_wall_wiring.rs` | 18 |
| `analytic_wind_zone_wiring.rs` | 18 |
| `audit_bimaterial.rs` | 18 |
| `audit_compressible.rs` | 18 |
| `audit_cubic_elastic_fem.rs` | 18 |
| `audit_debug_render.rs` | 18 |
| `audit_eulerian_grid.rs` | 18 |
| `audit_hyperelastic.rs` | 18 |
| `audit_rope.rs` | 18 |
| `determinism_golden.rs` | 18 |
| `determinism_golden_paths.rs` | 18 |
| `analytic_acoustic_wave_wiring.rs` | 17 |
| `analytic_anomaly_wiring.rs` | 17 |
| `analytic_atom_box_participant.rs` | 17 |
| `analytic_ccd_wiring.rs` | 17 |
| `analytic_gpu_sdf_wiring.rs` | 17 |
| `analytic_interpolation_wiring.rs` | 17 |
| `analytic_modal_wiring.rs` | 17 |
| `analytic_phase_change_wiring.rs` | 17 |
| `audit_articulation.rs` | 17 |
| `audit_audio_physics.rs` | 17 |
| `audit_ccd.rs` | 17 |
| `audit_fatigue.rs` | 17 |
| `audit_interpolation.rs` | 17 |
| `audit_laminate_failure.rs` | 17 |
| `indep_participant_laws.rs` | 17 |
| `participant_sdf_modifiers.rs` | 17 |
| `analytic_audio_physics_wiring.rs` | 16 |
| `analytic_damping_rayleigh_wiring.rs` | 16 |
| `analytic_fdtd_materials.rs` | 16 |
| `analytic_fluid_resident.rs` | 16 |
| `analytic_fracture_wiring.rs` | 16 |
| `analytic_lift_drag.rs` | 16 |
| `analytic_linear_elastic_fem.rs` | 16 |
| `analytic_privacy_wiring.rs` | 16 |
| `analytic_profiling_wiring.rs` | 16 |
| `analytic_rope_participant.rs` | 16 |
| `analytic_shape.rs` | 16 |
| `analytic_structural_solver_wiring.rs` | 16 |
| `analytic_vehicle_wiring.rs` | 16 |
| `analytic_wave_field_participant.rs` | 16 |
| `analytic_world_views.rs` | 16 |
| `armaly_backward_step.rs` | 16 |
| `audit_animation_blend.rs` | 16 |
| `audit_ellipsoid.rs` | 16 |
| `audit_flow_viz.rs` | 16 |
| `audit_gpu_sdf.rs` | 16 |
| `audit_maxwell_fdtd.rs` | 16 |
| `analytic_articulation_wiring.rs` | 15 |
| `analytic_dynamic_fem.rs` | 15 |
| `analytic_md_crowd_try_step.rs` | 15 |
| `analytic_multibody_dynamics.rs` | 15 |
| `analytic_pipeline_wiring.rs` | 15 |
| `analytic_rope_attach_wiring.rs` | 15 |
| `analytic_sdf_body_collider.rs` | 15 |
| `analytic_sdf_fem_mesh_wiring.rs` | 15 |
| `analytic_split_block.rs` | 15 |
| `analytic_thermoplastic_coupling.rs` | 15 |
| `analytic_thick_chain_bend_statics.rs` | 15 |
| `analytic_wind_zone_participant.rs` | 15 |
| `audit_fsi_advanced.rs` | 15 |
| `audit_modal.rs` | 15 |
| `audit_sdf_fem_mesh.rs` | 15 |
| `audit_sdf_force.rs` | 15 |
| `analytic_collision_mesh.rs` | 14 |
| `analytic_convex_decompose.rs` | 14 |
| `analytic_joint_motor_world.rs` | 14 |
| `analytic_pressure_solvers.rs` | 14 |
| `analytic_scene_io_wiring.rs` | 14 |
| `analytic_sdf_destruction_wiring.rs` | 14 |
| `analytic_sdf_manifold_wiring.rs` | 14 |
| `analytic_sensors.rs` | 14 |
| `analytic_smoke_fire_wiring.rs` | 14 |
| `analytic_thermal_wiring.rs` | 14 |
| `analytic_thick_chain_bend_step.rs` | 14 |
| `analytic_vehicle_scenario.rs` | 14 |
| `analytic_world_query_margins.rs` | 14 |
| `audit_box_collider.rs` | 14 |
| `audit_cylinder.rs` | 14 |
| `audit_material.rs` | 14 |
| `audit_nonunit_quaternion_sdf_collider.rs` | 14 |
| `audit_pressure.rs` | 14 |
| `audit_soft_body_cut.rs` | 14 |
| `sleep_skip.rs` | 14 |
| `soft_letters_oracle.rs` | 14 |
| `world_snapshot_v2.rs` | 14 |
| `analytic_anisotropic_wiring.rs` | 13 |
| `analytic_beam_stress_wiring.rs` | 13 |
| `analytic_csf_wiring.rs` | 13 |
| `analytic_cubic_elastic_fem_wiring.rs` | 13 |
| `analytic_dynamic_fem_corotational.rs` | 13 |
| `analytic_erosion_wiring.rs` | 13 |
| `analytic_filter_wiring.rs` | 13 |
| `analytic_gyroscopic.rs` | 13 |
| `analytic_interface_capture_wiring.rs` | 13 |
| `analytic_kinematic_loop_wiring.rs` | 13 |
| `analytic_math_wiring.rs` | 13 |
| `analytic_physics.rs` | 13 |
| `analytic_rans.rs` | 13 |
| `analytic_sdf_ccd_wiring.rs` | 13 |
| `analytic_sdf_contact_record.rs` | 13 |
| `analytic_sim_modifier_wiring.rs` | 13 |
| `analytic_sketch_wiring.rs` | 13 |
| `analytic_spring_joint.rs` | 13 |
| `analytic_touch_layers.rs` | 13 |
| `analytic_vehicle_participant.rs` | 13 |
| `audit_dynamic_fem.rs` | 13 |
| `audit_spatial.rs` | 13 |
| `audit_wind_zone.rs` | 13 |
| `default_configs.rs` | 13 |
| `determinism_golden_f32.rs` | 13 |
| `analytic_aeroelasticity_wiring.rs` | 12 |
| `analytic_broadphase_hybrid.rs` | 12 |
| `analytic_collision_mesh_gen_wiring.rs` | 12 |
| `analytic_contact_cache_wiring.rs` | 12 |
| `analytic_deformable_wiring.rs` | 12 |
| `analytic_fluid_pbf_density.rs` | 12 |
| `analytic_layer_adhesion_wiring.rs` | 12 |
| `analytic_particle_landing.rs` | 12 |
| `analytic_structural_fatigue_buckling_wiring.rs` | 12 |
| `analytic_sweep_sphere_inside.rs` | 12 |
| `analytic_touch.rs` | 12 |
| `audit_analytics_bridge.rs` | 12 |
| `audit_buckling.rs` | 12 |
| `audit_fillet_stress.rs` | 12 |
| `audit_laminate.rs` | 12 |
| `audit_plane_collider.rs` | 12 |
| `audit_plastic.rs` | 12 |
| `audit_transient_thermal.rs` | 12 |
| `audit_turbulence.rs` | 12 |
| `audit_wedge.rs` | 12 |
| `indep_molecular_pair_potential.rs` | 12 |
| `indep_orbit_kepler.rs` | 12 |
| `participant_access.rs` | 12 |
| `world_snapshot_cloth_rest.rs` | 12 |
| `world_snapshot_v4.rs` | 12 |
| `analytic_animation_blend_wiring.rs` | 11 |
| `analytic_contact_viz_wiring.rs` | 11 |
| `analytic_coupled_field.rs` | 11 |
| `analytic_flow_viz_wiring.rs` | 11 |
| `analytic_joint_break_world.rs` | 11 |
| `analytic_mass_properties.rs` | 11 |
| `analytic_physics2d_tethers.rs` | 11 |
| `analytic_polar_decomposition.rs` | 11 |
| `analytic_pressure_wiring.rs` | 11 |
| `analytic_sdf_adaptive_wiring.rs` | 11 |
| `analytic_sdf_ccd_borrowed_field.rs` | 11 |
| `analytic_temperature_rise.rs` | 11 |
| `analytic_thick_chain_anchor.rs` | 11 |
| `analytic_thick_chain_shares.rs` | 11 |
| `analytic_tight_world_aabb.rs` | 11 |
| `analytic_vibration_wall_wiring.rs` | 11 |
| `audit_anisotropic_friction.rs` | 11 |
| `audit_contact_cache.rs` | 11 |
| `audit_creep_longterm.rs` | 11 |
| `audit_kinematic_loop.rs` | 11 |
| `audit_nonunit_quaternion_entry.rs` | 11 |
| `audit_piezoelectric.rs` | 11 |
| `audit_rolling_contact.rs` | 11 |
| `audit_sdf_wind_field.rs` | 11 |
| `audit_vibration_wall.rs` | 11 |
| `fluid_tank_wall.rs` | 11 |
| `indep_linear_solver_krylov.rs` | 11 |
| `indep_participant_order.rs` | 11 |
| `law_id_world.rs` | 11 |
| `sleep_skip_park_guards.rs` | 11 |
| `analytic_atmosphere_isa1976.rs` | 10 |
| `analytic_bridging_wiring.rs` | 10 |
| `analytic_cfd_flow_bc.rs` | 10 |
| `analytic_cloth_rest_tether.rs` | 10 |
| `analytic_cubic_hyperelastic.rs` | 10 |
| `analytic_fsi_advanced_wiring.rs` | 10 |
| `analytic_linear_elastic_fem_wiring_additional.rs` | 10 |
| `analytic_magnetic_fluid_surface.rs` | 10 |
| `analytic_molecular_dynamics.rs` | 10 |
| `analytic_particle_run_off.rs` | 10 |
| `analytic_physics2d_contact_normals.rs` | 10 |
| `analytic_physics2d_wiring.rs` | 10 |
| `analytic_sdf_ccd_step_limit.rs` | 10 |
| `analytic_sdf_sph_wiring.rs` | 10 |
| `analytic_sleep_spring_creep.rs` | 10 |
| `analytic_snapshot_material_table.rs` | 10 |
| `analytic_thick_chain.rs` | 10 |
| `analytic_world_query_curved_casts.rs` | 10 |
| `audit_filament_db.rs` | 10 |
| `audit_smoke_fire.rs` | 10 |
| `coupling_channel_inventory.rs` | 10 |
| `fix128_vs_f64_coupling_hypotheses.rs` | 10 |
| `indep_aero_atmosphere.rs` | 10 |
| `mat3_inverse_range.rs` | 10 |
| `analytic_adaptive_dt.rs` | 9 |
| `analytic_anisotropic_friction_wiring.rs` | 9 |
| `analytic_character_state_wiring.rs` | 9 |
| `analytic_contact_forces.rs` | 9 |
| `analytic_event_sleeping_wiring.rs` | 9 |
| `analytic_flip_scatter.rs` | 9 |
| `analytic_fluid_box_boundary.rs` | 9 |
| `analytic_laminate_failure_wiring.rs` | 9 |
| `analytic_magnet_induced_dipole.rs` | 9 |
| `analytic_magnet_world.rs` | 9 |
| `analytic_material_wiring.rs` | 9 |
| `analytic_quadratic_fem.rs` | 9 |
| `analytic_quadratic_hyperelastic.rs` | 9 |
| `analytic_ragdoll_wiring.rs` | 9 |
| `analytic_rans_wall_function.rs` | 9 |
| `analytic_rotor.rs` | 9 |
| `analytic_split_fall.rs` | 9 |
| `analytic_static_contact_response.rs` | 9 |
| `analytic_structural_creep_per_material.rs` | 9 |
| `analytic_thermoplastic_softening.rs` | 9 |
| `analytic_thick_chain_bend.rs` | 9 |
| `analytic_touch_limits.rs` | 9 |
| `analytic_world_query_precision.rs` | 9 |
| `audit_acoustic_wave.rs` | 9 |
| `audit_c_trimesh.rs` | 9 |
| `audit_heatmap.rs` | 9 |
| `audit_non_newtonian.rs` | 9 |
| `audit_prestressed.rs` | 9 |
| `indep_crowd_social_force.rs` | 9 |
| `law_g2_tie_classes.rs` | 9 |
| `state_digest.rs` | 9 |
| `step_entries_refusal.rs` | 9 |
| `vehicle_dynamics_degenerate.rs` | 9 |
| `analytic_added_mass_coupling.rs` | 8 |
| `analytic_broadphase.rs` | 8 |
| `analytic_contact_event_normals.rs` | 8 |
| `analytic_cubic_fem.rs` | 8 |
| `analytic_fillet_stress_wiring.rs` | 8 |
| `analytic_fluid_block_wiring.rs` | 8 |
| `analytic_fluid_solid_refusal.rs` | 8 |
| `analytic_ik_physics_bridge_wiring.rs` | 8 |
| `analytic_math_util_wiring.rs` | 8 |
| `analytic_metric_broadphase.rs` | 8 |
| `analytic_mpm2d_implicit.rs` | 8 |
| `analytic_mpm2d_plastic.rs` | 8 |
| `analytic_netcode_prediction.rs` | 8 |
| `analytic_pressure_distributed.rs` | 8 |
| `analytic_print_orientation_wiring.rs` | 8 |
| `analytic_sdf_generation_wake.rs` | 8 |
| `analytic_step_multigrid.rs` | 8 |
| `analytic_tgs_joints_in_substep.rs` | 8 |
| `analytic_thermal_stress_wiring.rs` | 8 |
| `analytic_touch_release_settle.rs` | 8 |
| `analytic_wall_model.rs` | 8 |
| `audit_c_cfd_solver.rs` | 8 |
| `audit_damping_rayleigh.rs` | 8 |
| `audit_error.rs` | 8 |
| `audit_filter.rs` | 8 |
| `audit_layer_adhesion.rs` | 8 |
| `audit_profiling.rs` | 8 |
| `cloth_resident_compare.rs` | 8 |
| `indep_aero_lift_drag.rs` | 8 |
| `indep_euler_fv_riemann.rs` | 8 |
| `indep_molecular_dynamics.rs` | 8 |
| `indep_orbit_nbody.rs` | 8 |
| `mesh_conformity.rs` | 8 |
| `world_snapshot_previous_semantics.rs` | 8 |
| `analytic_axis_lock.rs` | 7 |
| `analytic_ccd_adaptive_substeps_wiring.rs` | 7 |
| `analytic_cloth_area_constraint.rs` | 7 |
| `analytic_coupled_wiring.rs` | 7 |
| `analytic_deformable_static_sag.rs` | 7 |
| `analytic_electromagnetic_wiring.rs` | 7 |
| `analytic_fluid_periodic.rs` | 7 |
| `analytic_frame_input_wire.rs` | 7 |
| `analytic_hyperelastic_degenerate.rs` | 7 |
| `analytic_joint_reaction_per_type.rs` | 7 |
| `analytic_joint_settle.rs` | 7 |
| `analytic_multigrid.rs` | 7 |
| `analytic_non_newtonian_wiring.rs` | 7 |
| `analytic_overflow_flag_predicate.rs` | 7 |
| `analytic_particle_run_off_crotch.rs` | 7 |
| `analytic_physics2d_joints.rs` | 7 |
| `analytic_piezoelectric_wiring.rs` | 7 |
| `analytic_rng_wiring.rs` | 7 |
| `analytic_sdf_dynamic_collider_world.rs` | 7 |
| `analytic_sketch_generic.rs` | 7 |
| `analytic_soft_body_cut_wiring.rs` | 7 |
| `analytic_yee_grid_participant.rs` | 7 |
| `elastoplastic_increment_api.rs` | 7 |
| `fsi_advanced_sub_iteration.rs` | 7 |
| `indep_aero_rotor.rs` | 7 |
| `mesh_quality.rs` | 7 |
| `trimesh_raycast_bruteforce.rs` | 7 |
| `wm07_reset_and_rollback_contract.rs` | 7 |
| `analytic_analytics_bridge_wiring.rs` | 6 |
| `analytic_assign.rs` | 6 |
| `analytic_bvh_leaf_aabb_wiring.rs` | 6 |
| `analytic_fluid_sdf_body.rs` | 6 |
| `analytic_geometry_helpers.rs` | 6 |
| `analytic_isotropic_inertia.rs` | 6 |
| `analytic_mass_properties_exactness.rs` | 6 |
| `analytic_metric_wiring.rs` | 6 |
| `analytic_query_box_range.rs` | 6 |
| `analytic_sdf_distance_query.rs` | 6 |
| `analytic_sleep_by_time.rs` | 6 |
| `analytic_sleep_skip_contact_memory.rs` | 6 |
| `analytic_support_volume_wiring.rs` | 6 |
| `analytic_thermoelastic.rs` | 6 |
| `analytic_thermoelastic_channel.rs` | 6 |
| `analytic_thick_chain_entry.rs` | 6 |
| `analytic_thick_chain_neo_hookean.rs` | 6 |
| `analytic_warp_risk_wiring.rs` | 6 |
| `analytic_world_query_touching.rs` | 6 |
| `audit_c_joint_extra.rs` | 6 |
| `audit_contact_modifier_once.rs` | 6 |
| `cloth_body_contact.rs` | 6 |
| `cloth_fluid_sub_iteration.rs` | 6 |
| `cloth_sleep_oracle.rs` | 6 |
| `cloth_state_digest.rs` | 6 |
| `hanging_node_effect.rs` | 6 |
| `indep_fdtd_materials.rs` | 6 |
| `indep_free_rotation_closed_forms.rs` | 6 |
| `indep_medium_conservation.rs` | 6 |
| `maxwell_fdtd_state.rs` | 6 |
| `p3_quadrature_fix128.rs` | 6 |
| `vehicle_update_bits.rs` | 6 |
| `wm01_overflow_is_not_silent.rs` | 6 |
| `wm08_checksum_coverage.rs` | 6 |
| `analytic_bounding_radius_range.rs` | 5 |
| `analytic_brush_tire_params.rs` | 5 |
| `analytic_cfd_wall_bc.rs` | 5 |
| `analytic_cloth_crossings_wiring.rs` | 5 |
| `analytic_contact_static_friction.rs` | 5 |
| `analytic_euler_fv_participant.rs` | 5 |
| `analytic_fix128_transcendentals.rs` | 5 |
| `analytic_fluid_damping_rate.rs` | 5 |
| `analytic_hyperelastic_mms_order.rs` | 5 |
| `analytic_magic_formula_tire_params.rs` | 5 |
| `analytic_math_ln.rs` | 5 |
| `analytic_quadratic_mesh_edges_wiring.rs` | 5 |
| `analytic_shaped_sphere_contacts.rs` | 5 |
| `analytic_solver_tgs_dispatch_wiring.rs` | 5 |
| `analytic_state_rollback_contact_memory.rs` | 5 |
| `analytic_state_rollback_outside_writes.rs` | 5 |
| `analytic_step_limit_refusal.rs` | 5 |
| `analytic_transient_fem_participant.rs` | 5 |
| `analytic_world_query_long_paths.rs` | 5 |
| `analytic_world_query_twisted_cells.rs` | 5 |
| `analytic_xpbd_velocity.rs` | 5 |
| `audit_c_buckling.rs` | 5 |
| `audit_c_collider.rs` | 5 |
| `audit_c_force.rs` | 5 |
| `audit_c_laminate.rs` | 5 |
| `audit_dangling_joint.rs` | 5 |
| `audit_solver_bridge_modifier.rs` | 5 |
| `determinism_from_f64.rs` | 5 |
| `determinism_golden_contacts.rs` | 5 |
| `engineering_oracles.rs` | 5 |
| `faulted_world_refuses_changes.rs` | 5 |
| `fix128_product_rounding.rs` | 5 |
| `indep_contact_restitution_friction.rs` | 5 |
| `indep_world_try_step_faults.rs` | 5 |
| `mms_linear_elastic.rs` | 5 |
| `reduction_order_independence.rs` | 5 |
| `trimesh_raycast_exact.rs` | 5 |
| `world_snapshot_broadphase_kind_sensitivity.rs` | 5 |
| `analytic_adaptive_refinement_high_order.rs` | 4 |
| `analytic_broadphase_overflow_kinds.rs` | 4 |
| `analytic_contact_friction_cap.rs` | 4 |
| `analytic_critically_damped_tether.rs` | 4 |
| `analytic_damping_rate.rs` | 4 |
| `analytic_joint_break_bridge.rs` | 4 |
| `analytic_kinematic_impact.rs` | 4 |
| `analytic_sdf_dynamic_collider_pose.rs` | 4 |
| `analytic_shaped_static_contact.rs` | 4 |
| `analytic_slider_reaction_limit.rs` | 4 |
| `analytic_speed_pass_balls.rs` | 4 |
| `analytic_static_plane_side.rs` | 4 |
| `analytic_step_default_projection.rs` | 4 |
| `analytic_vec_small_length.rs` | 4 |
| `analytic_world_query_boundaries.rs` | 4 |
| `analytic_world_query_cylinder_sphere.rs` | 4 |
| `audit_bridge_self_joint.rs` | 4 |
| `audit_c_creep_longterm.rs` | 4 |
| `audit_c_joint.rs` | 4 |
| `audit_c_linear_elastic_fem.rs` | 4 |
| `audit_c_plane_collider.rs` | 4 |
| `determinism_golden_coverage.rs` | 4 |
| `determinism_physics2d_step_digest.rs` | 4 |
| `determinism_zero_tie.rs` | 4 |
| `indep_shaped_sphere_rest_heights.rs` | 4 |
| `law_g7_boundaries.rs` | 4 |
| `locking_p1.rs` | 4 |
| `p2_oracle_design.rs` | 4 |
| `p2_quadrature_fix128.rs` | 4 |
| `refinement_conformity.rs` | 4 |
| `spatial_hash_range.rs` | 4 |
| `tgs_stable_cache_keys.rs` | 4 |
| `world_ccd_off_bit_identity.rs` | 4 |
| `world_participant_errors.rs` | 4 |
| `world_snapshot_history_independence.rs` | 4 |
| `world_snapshot_main_v7.rs` | 4 |
| `world_snapshot_xv_88cf6f85.rs` | 4 |
| `world_snapshot_xv_e90000da.rs` | 4 |
| `analytic_axial_support.rs` | 3 |
| `analytic_body_attachments.rs` | 3 |
| `analytic_boundary_faces.rs` | 3 |
| `analytic_contact_filter_parallel_once.rs` | 3 |
| `analytic_contact_filter_velocity_pass.rs` | 3 |
| `analytic_displaced_overlap.rs` | 3 |
| `analytic_electromagnetic_world_motion.rs` | 3 |
| `analytic_fluid_boundary_support.rs` | 3 |
| `analytic_joint_break_transmits_nothing.rs` | 3 |
| `analytic_joint_compliance_xpbd.rs` | 3 |
| `analytic_large_rotation.rs` | 3 |
| `analytic_physical_pendulum.rs` | 3 |
| `analytic_resting_box_manifold.rs` | 3 |
| `analytic_restitution_phase.rs` | 3 |
| `analytic_shape_with_rotation_wiring.rs` | 3 |
| `analytic_sphere_inertia.rs` | 3 |
| `analytic_static_hit_events.rs` | 3 |
| `analytic_static_plane_rollback.rs` | 3 |
| `analytic_static_target.rs` | 3 |
| `analytic_thick_chain_pocket.rs` | 3 |
| `analytic_thick_chain_restore.rs` | 3 |
| `analytic_thick_chain_wall_corner.rs` | 3 |
| `analytic_world_query_round_solids.rs` | 3 |
| `audit_bvh_alloc.rs` | 3 |
| `audit_c_coupled_field.rs` | 3 |
| `audit_c_hyperelastic.rs` | 3 |
| `audit_c_laminate_failure.rs` | 3 |
| `audit_c_math.rs` | 3 |
| `audit_c_turbulence.rs` | 3 |
| `audit_gpu_bridge.rs` | 3 |
| `audit_nonunit_quaternion_compound.rs` | 3 |
| `audit_privacy_noise_secrecy.rs` | 3 |
| `fix128_bit_identity.rs` | 3 |
| `fix128_div_int.rs` | 3 |
| `fix128_vec_div.rs` | 3 |
| `indep_tgs_pendulum_static_plane.rs` | 3 |
| `indep_world_try_step_snapshot.rs` | 3 |
| `overflow_flag_previous_bits.rs` | 3 |
| `panic_paths_fault_the_world.rs` | 3 |
| `parallel_batch_coloring.rs` | 3 |
| `participant_semantics_id.rs` | 3 |
| `sleep_skip_snapshot.rs` | 3 |
| `wm01_flag_survives_rollback.rs` | 3 |
| `wm08_prev_state_coverage.rs` | 3 |
| `wm08_state_coverage.rs` | 3 |
| `analytic_bridge_linear_contact_law.rs` | 2 |
| `analytic_bvh_quantise_range.rs` | 2 |
| `analytic_cast_large_direction.rs` | 2 |
| `analytic_cfd_fractional_step_time_order.rs` | 2 |
| `analytic_compliant_rest.rs` | 2 |
| `analytic_fluid_dam_break.rs` | 2 |
| `analytic_fluid_tank_containment.rs` | 2 |
| `analytic_gjk_separation_distance.rs` | 2 |
| `analytic_impulse_sign_exact.rs` | 2 |
| `analytic_impulsive_burn_vis_viva.rs` | 2 |
| `analytic_mesh_grazing_cast.rs` | 2 |
| `analytic_pair_pre_projection.rs` | 2 |
| `analytic_restitution_stack_and_cradle.rs` | 2 |
| `analytic_rocking_block.rs` | 2 |
| `analytic_rotation_integration.rs` | 2 |
| `analytic_scalar_field_first_order_decay.rs` | 2 |
| `analytic_sin_cos_small_angle.rs` | 2 |
| `analytic_sphere_exact_contact.rs` | 2 |
| `analytic_stack_force.rs` | 2 |
| `analytic_tgs_backend_coverage.rs` | 2 |
| `analytic_tgs_contact_separation.rs` | 2 |
| `analytic_tgs_rotation.rs` | 2 |
| `analytic_xpbd_angular_velocity.rs` | 2 |
| `audit_c_fatigue.rs` | 2 |
| `audit_neural_alloc.rs` | 2 |
| `cfd_parallel_determinism.rs` | 2 |
| `determinism_cloth_step_digest.rs` | 2 |
| `determinism_euler_fv_bits.rs` | 2 |
| `determinism_static_plane.rs` | 2 |
| `fix128_one_product_definition.rs` | 2 |
| `float_environment.rs` | 2 |
| `indep_world_try_step_noop.rs` | 2 |
| `mesh_to_fem_stress.rs` | 2 |
| `participant_panic_leaves_world_faulted.rs` | 2 |
| `poisoned_world_fault.rs` | 2 |
| `test_profile_checks.rs` | 2 |
| `wm07_rollback_event_parity.rs` | 2 |
| `world_query_previous_bits.rs` | 2 |
| `analytic_add_force_is_immediate.rs` | 1 |
| `analytic_deformable_integrators.rs` | 1 |
| `analytic_fem_convergence.rs` | 1 |
| `analytic_flat_landing.rs` | 1 |
| `analytic_fluid_newton_fixture.rs` | 1 |
| `analytic_four_bar_freudenstein.rs` | 1 |
| `analytic_hilbert_breakdown_boundary.rs` | 1 |
| `analytic_hypot3_max_tie.rs` | 1 |
| `analytic_mpm2d_mass.rs` | 1 |
| `analytic_no_ghost_contact.rs` | 1 |
| `analytic_pd_step_response.rs` | 1 |
| `analytic_ray_scale_threshold.rs` | 1 |
| `analytic_resting_box_mirror.rs` | 1 |
| `analytic_restitution_threshold.rs` | 1 |
| `analytic_restitution_touch_phase.rs` | 1 |
| `analytic_rope_catenary.rs` | 1 |
| `analytic_sdf_fem_mesh_flat_face.rs` | 1 |
| `analytic_simultaneous_impact.rs` | 1 |
| `analytic_sphere_landing_depth.rs` | 1 |
| `analytic_wind_zone_terminal_velocity.rs` | 1 |
| `analytic_world_query_near_contact.rs` | 1 |
| `audit_c_plastic.rs` | 1 |
| `c_world_fault_codes.rs` | 1 |
| `determinism_sdf_collider.rs` | 1 |
| `law_check_cast.rs` | 1 |
| `netcode_rollback_full_state.rs` | 1 |
| `ray_query_previous_bits.rs` | 1 |
| `tgs_joints_static_colliders.rs` | 1 |

---

## How to Contribute

When an oracle goes green:
1. Remove `#[ignore]` from the test (and the companion test that pins the old behaviour, if the reason says so)
2. Implement the corresponding functionality in `src/`
3. Run `cargo test <test_name>` to verify

