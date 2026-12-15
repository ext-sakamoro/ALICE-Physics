#!/usr/bin/env bash
# Mutations of the read-time walled-field checks: every entry that reads an
# SDF field checks it when it reads it (a field answers through `&self` and may
# change its answers after any constructor checked them, so these checks are
# the gate). Each probe drops one check (its refusal is filtered out) and runs
# the public test that switches the field after construction (the bridged
# step entry, under feature gpu-solver-bridge, is in
# scripts/walled_entry_bridge_mutants.sh), through
# scripts/mutant_probe.py (exact test name, base run first). Prints one line
# per probe. The road probes of a vehicle frame have 4 more (E22-E25): a
# probe's refusal swallowed (the update writes over the road that refused);
# the update's read of the road's refusal() dropped (a road that says it
# refuses while its probe still traces is written over); every vehicle updated
# inside the probe loop (the first vehicle written before the second is
# refused); and the frame's own road check dropped (a frame with no vehicle,
# which probes nothing, steps over a walled road). Two more probe the reach
# rule itself (E26-E27): the two refusals collapsed (a field with no positive
# clearance reported as a reach over it), and the boundary made strict (a
# reach equal to the clearance refused). E28 drops the per-node re-read of
# Mpm2d::set_walls_from_sdf (feature mpm2d): a field whose clearance drops to 0
# while the walls are sampled is read to the last node and its walls kept.
# E28c drops the put-back of the walls set before a refused call. E28b drops
# the entry check of set_walls_from_sdf: set_walls refuses a bad friction
# before it reads a node, so the entry check is the only one that refuses a
# field with no clearance given with such a friction.
#
# Each read of a walled field is checked twice: at its entry (to make the
# CheckedReach token the read takes) and again at the read itself (the
# token's re-read in collide_*_checked, ray_march_checked and the particle
# reader). A token cannot be made outside src/sdf_collider.rs, so dropping
# one of the two checks of an entry leaves the other, which refuses with the
# same value, as long as the entry goes on to the read. These single-site
# mutations are equivalent and not probed:
# - E07 (ray_march_sdf's entry check): ray_march_checked's re-read refuses
#   with the same NoClearance { clearance: 0 } before the first step;
# - E08 (collide_point_sdf_within's entry check): collide_point_checked's
#   re-read refuses with the same value (reach = the margin);
# - E11 (collide_aabb_sdf's entry check): collide_points_checked's re-read
#   refuses with the same value (reach 0).
# The combined drop (no check at the entry nor at the read) is probed by C01
# (every re-read skipped) and C07a-d (the reach rule disabled, every check
# passes) in scripts/checked_reach_mutants.sh, against the tests of E08,
# E11, E07 and E12. Three entry checks are probed alone, since their entry
# can return before any read: the particle landing step's and run-off
# step's start checks (E05b, E05c: a step of length zero reads nothing),
# and WorldRayCaster::refuse_unmarchable (E12: a ray with no direction
# reads nothing, and `any` stops at a body it hits first). E09 and E10
# drop the radius from both the entry's token and the read (two sites, one
# mutation).
#
#   MUT|<name>|<test>|exit=<code>|<KILLED|SURVIVED|UNVIABLE|NOTHING|BAD_MUTATION|BASE_FAILED|NOT_RESTORED>
#
# and exits 0 only when every probe is KILLED and 29 lines were printed. Run
# from the repository root:
#
#   bash scripts/walled_entry_mutants.sh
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
    # EXPECT (when set for one probe) is the oracle's own panic text: a failure
    # without it reads exit 8, not a kill
    python3 scripts/mutant_probe.py --file "$file" --from "$from" --to "$to" --base \
        ${EXPECT:+--expect "$EXPECT"} -- --locked --profile ci-test $@ "$test" -- --exact > "/tmp/mut-$name.log" 2>&1
    local rc=$?
    echo "MUT|$name|$test|exit=$rc|$(verdict "$rc")"
    count=$((count + 1))
    [ "$rc" = 0 ] || fail=1
}

probe E01_cloth src/cloth.rs cloth_step_with_sdf_refuses_a_thickness_over_the_clearance \
    $'    pub fn step_with_sdf(\n        &mut self,\n        dt: Fix128,\n        sdf_colliders: &[SdfCollider],\n    ) -> Result<(), crate::world_shape_query::WalledQueryRefusal> {\n        if let Some(refusal) = crate::sdf_collider::colliders_reach_refusal(\n            sdf_colliders,\n            self.config.thickness.to_f32(),\n        ) {' \
    $'    pub fn step_with_sdf(\n        &mut self,\n        dt: Fix128,\n        sdf_colliders: &[SdfCollider],\n    ) -> Result<(), crate::world_shape_query::WalledQueryRefusal> {\n        if let Some(refusal) = crate::sdf_collider::colliders_reach_refusal(\n            sdf_colliders,\n            self.config.thickness.to_f32(),\n        ).filter(|_| false) {' \
    --test analytic_walled_step_refusal
probe E02_deformable src/deformable.rs deformable_step_with_sdf_refuses_a_field_without_clearance \
    $'    pub fn step_with_sdf(\n        &mut self,\n        dt: Fix128,\n        sdf_colliders: &[SdfCollider],\n    ) -> Result<(), crate::world_shape_query::WalledQueryRefusal> {\n        if let Some(refusal) = crate::sdf_collider::colliders_reach_refusal(sdf_colliders, 0.0) {' \
    $'    pub fn step_with_sdf(\n        &mut self,\n        dt: Fix128,\n        sdf_colliders: &[SdfCollider],\n    ) -> Result<(), crate::world_shape_query::WalledQueryRefusal> {\n        if let Some(refusal) = crate::sdf_collider::colliders_reach_refusal(sdf_colliders, 0.0).filter(|_| false) {' \
    --test analytic_walled_step_refusal
probe E03_fluid src/fluid.rs fluid_step_with_sdf_refuses_a_field_without_clearance \
    $'    pub fn step_with_sdf(\n        &mut self,\n        dt: Fix128,\n        sdf_colliders: &[SdfCollider],\n    ) -> Result<(), FluidSdfStepRefusal> {\n        if let Some(refusal) = crate::sdf_collider::colliders_reach_refusal(sdf_colliders, 0.0) {' \
    $'    pub fn step_with_sdf(\n        &mut self,\n        dt: Fix128,\n        sdf_colliders: &[SdfCollider],\n    ) -> Result<(), FluidSdfStepRefusal> {\n        if let Some(refusal) = crate::sdf_collider::colliders_reach_refusal(sdf_colliders, 0.0).filter(|_| false) {' \
    --test analytic_walled_step_refusal
probe E04_boundary_map src/fluid_boundary_map.rs a_boundary_map_refuses_a_wrapper_over_walls \
    $'    pub fn from_sdf(\n        sdf: &SdfCollider,\n        lo: Vec3Fix,\n        hi: Vec3Fix,\n        step: Fix128,\n        rest_density: Fix128,\n        kernel_radius: Fix128,\n    ) -> Result<Self, WalledFieldRefusal> {\n        if let Some(refusal) = crate::sdf_collider::walled_refusal(&*sdf.field) {' \
    $'    pub fn from_sdf(\n        sdf: &SdfCollider,\n        lo: Vec3Fix,\n        hi: Vec3Fix,\n        step: Fix128,\n        rest_density: Fix128,\n        kernel_radius: Fix128,\n    ) -> Result<Self, WalledFieldRefusal> {\n        if let Some(refusal) = crate::sdf_collider::walled_refusal(&*sdf.field).filter(|_| false) {' \
    --test analytic_walled_field_entries
probe E05_particle_field_reread src/particle.rs a_field_lowered_between_two_reads_of_a_landing_step_leaves_everything_as_it_was \
    $'            LandingTarget::Field(field) => self.token().read(*field, 1.0, 0.0),' \
    $'            LandingTarget::Field(field) => {\n                let _ = field;\n                Ok(())\n            }' \
    --test analytic_walled_field_entries
probe E05b_landing_start_check src/particle.rs a_zero_length_landing_step_still_refuses_a_walled_field_target \
    $'        let result = refuse_walled_targets(targets, &mut tokens).and_then(|()| {\n            if dt.is_zero() {\n                return Ok(Vec::new());' \
    $'        let result = refuse_walled_targets(targets, &mut tokens).or(Ok(())).and_then(|()| {\n            if dt.is_zero() {\n                return Ok(Vec::new());' \
    --test analytic_walled_field_entries
probe E05c_run_off_start_check src/particle.rs a_zero_length_landing_step_still_refuses_a_walled_field_target \
    $'        let result = refuse_walled_targets(targets, &mut tokens).and_then(|()| {\n            if dt.is_zero() {\n                return Ok(RunOffEvents::default());' \
    $'        let result = refuse_walled_targets(targets, &mut tokens).or(Ok(())).and_then(|()| {\n            if dt.is_zero() {\n                return Ok(RunOffEvents::default());' \
    --test analytic_walled_field_entries
probe E06_sphere_trace src/sdf_ccd.rs sphere_trace_refuses_a_wrapper_over_walls \
    $'pub fn sphere_trace_sdf_field<F: SdfQuery + ?Sized>(\n    start: Vec3Fix,\n    displacement: Vec3Fix,\n    radius: Fix128,\n    field: &F,\n    frame: &SdfFrame,\n    config: &SdfCcdConfig,\n) -> Result<Option<TOI>, WalledFieldRefusal> {\n    let radius_f32 = radius.to_f32();\n    if let Some(refusal) = crate::sdf_collider::reach_refusal(field, frame.scale_f32(), radius_f32)' \
    $'pub fn sphere_trace_sdf_field<F: SdfQuery + ?Sized>(\n    start: Vec3Fix,\n    displacement: Vec3Fix,\n    radius: Fix128,\n    field: &F,\n    frame: &SdfFrame,\n    config: &SdfCcdConfig,\n) -> Result<Option<TOI>, WalledFieldRefusal> {\n    let radius_f32 = radius.to_f32();\n    if let Some(refusal) = crate::sdf_collider::reach_refusal(field, frame.scale_f32(), radius_f32).filter(|_| false)' \
    --test analytic_walled_field_entries
probe E09_sphere_contact src/sdf_collider.rs a_sphere_contact_wider_than_the_clearance_is_refused \
    $'    let token = checked_reach(field, frame.scale_f32(), radius.to_f32() + margin)?;\n    collide_sphere_checked(center, radius, field, frame, margin, &token)\n}\n\n/// [`collide_sphere_sdf_within`] with a [`CheckedReach`] made for this field\n/// and scale: the walls and clearance are read again (reach\n/// `radius + margin`) and refused as [`reach_refusal`] refuses them, then the\n/// sphere is tested.\n#[cfg(feature = "std")]\npub(crate) fn collide_sphere_checked<F: SdfQuery + ?Sized>(\n    center: Vec3Fix,\n    radius: Fix128,\n    field: &F,\n    frame: &SdfFrame,\n    margin: f32,\n    token: &CheckedReach,\n) -> Result<Option<Contact>, WalledFieldRefusal> {\n    token.read(field, frame.scale_f32(), radius.to_f32() + margin)?;' \
    $'    let token = checked_reach(field, frame.scale_f32(), margin)?;\n    collide_sphere_checked(center, radius, field, frame, margin, &token)\n}\n\n/// [`collide_sphere_sdf_within`] with a [`CheckedReach`] made for this field\n/// and scale: the walls and clearance are read again (reach\n/// `radius + margin`) and refused as [`reach_refusal`] refuses them, then the\n/// sphere is tested.\n#[cfg(feature = "std")]\npub(crate) fn collide_sphere_checked<F: SdfQuery + ?Sized>(\n    center: Vec3Fix,\n    radius: Fix128,\n    field: &F,\n    frame: &SdfFrame,\n    margin: f32,\n    token: &CheckedReach,\n) -> Result<Option<Contact>, WalledFieldRefusal> {\n    token.read(field, frame.scale_f32(), margin)?;' \
    --test analytic_walled_field_entries
probe E10_capsule src/sdf_collider.rs a_capsule_contact_wider_than_the_clearance_is_refused \
    $'    let token = checked_reach_of(sdf, radius.to_f32())?;\n    collide_capsule_checked(a, b, radius, sdf, 0.0, &token)\n}\n\n/// [`collide_capsule_sdf`] with a speculative `margin` (see\n/// [`collide_sphere_sdf_within`]) and a [`CheckedReach`] made for `sdf`: the\n/// walls and clearance are read again (reach `radius + margin`) and refused\n/// as [`reach_refusal`] refuses them, then the three spheres are tested.\n#[cfg(feature = "std")]\npub(crate) fn collide_capsule_checked(\n    a: Vec3Fix,\n    b: Vec3Fix,\n    radius: Fix128,\n    sdf: &SdfCollider,\n    margin: f32,\n    token: &CheckedReach,\n) -> Result<Option<Contact>, WalledFieldRefusal> {\n    token.read_collider(sdf, radius.to_f32() + margin)?;' \
    $'    let token = checked_reach_of(sdf, 0.0)?;\n    collide_capsule_checked(a, b, radius, sdf, 0.0, &token)\n}\n\n/// [`collide_capsule_sdf`] with a speculative `margin` (see\n/// [`collide_sphere_sdf_within`]) and a [`CheckedReach`] made for `sdf`: the\n/// walls and clearance are read again (reach `radius + margin`) and refused\n/// as [`reach_refusal`] refuses them, then the three spheres are tested.\n#[cfg(feature = "std")]\npub(crate) fn collide_capsule_checked(\n    a: Vec3Fix,\n    b: Vec3Fix,\n    radius: Fix128,\n    sdf: &SdfCollider,\n    margin: f32,\n    token: &CheckedReach,\n) -> Result<Option<Contact>, WalledFieldRefusal> {\n    token.read_collider(sdf, margin)?;' \
    --test analytic_walled_field_entries
probe E12_ray_caster_entry src/shape_raycast.rs a_ray_that_reads_no_sdf_collider_still_refuses_a_walled_one \
    $'                    crate::sdf_collider::reach_refusal(&*sdf.field, sdf.scale_f32, 0.0)\n                {\n                    return Err(crate::world_shape_query::WalledQueryRefusal { collider, refusal });' \
    $'                    crate::sdf_collider::reach_refusal(&*sdf.field, sdf.scale_f32, 0.0).filter(|_| false)\n                {\n                    return Err(crate::world_shape_query::WalledQueryRefusal { collider, refusal });' \
    --test analytic_walled_field_entries
probe E13_world_step src/solver.rs the_steps_refuse_a_clearance_lowered_after_the_collider_was_added \
    $'            crate::sdf_collider::reach_refusal(&*sdf.field, scale, reach.to_f32())\n                .map(|refusal| crate::sdf_collider::WalledBodyRefusal { body, refusal })' \
    $'            crate::sdf_collider::reach_refusal(&*sdf.field, scale, reach.to_f32())\n                .map(|refusal| crate::sdf_collider::WalledBodyRefusal { body, refusal }).filter(|_| false)' \
    --test analytic_walled_step_refusal
probe E14_chain_step src/thick_chain.rs a_chain_step_refuses_a_wrapper_over_walls \
    $'    pub fn step_in<F: SdfQuery>(\n        &mut self,\n        dt: Fix128,\n        walls: &F,\n        accel: &[P2],\n    ) -> Result<(), ThickChainError> {\n        if crate::sdf_collider::walled_refusal(walls).is_some() {' \
    $'    pub fn step_in<F: SdfQuery>(\n        &mut self,\n        dt: Fix128,\n        walls: &F,\n        accel: &[P2],\n    ) -> Result<(), ThickChainError> {\n        if crate::sdf_collider::walled_refusal(walls).is_some() && false {' \
    --test analytic_walled_field_entries
probe E15_chain_stretch src/thick_chain.rs a_chain_free_stretch_refuses_a_wrapper_over_walls \
    $'    pub fn free_stretch<F: SdfQuery>(\n        &self,\n        k: usize,\n        walls: &F,\n    ) -> Result<Fix128, ThickChainError> {\n        if crate::sdf_collider::walled_refusal(walls).is_some() {' \
    $'    pub fn free_stretch<F: SdfQuery>(\n        &self,\n        k: usize,\n        walls: &F,\n    ) -> Result<Fix128, ThickChainError> {\n        if crate::sdf_collider::walled_refusal(walls).is_some() && false {' \
    --test analytic_walled_field_entries
probe E16_thickness_at src/thin_wall.rs thickness_at_a_point_refuses_a_wrapper_over_walls \
    $'pub fn measure_thickness_at(\n    sdf: &dyn SdfField,\n    surface_point: Vec3Fix,\n    outward_normal: (f32, f32, f32),\n    config: &ThinWallConfig,\n) -> Result<Option<Fix128>, WalledFieldRefusal> {\n    if let Some(refusal) = crate::sdf_collider::walled_refusal(sdf) {' \
    $'pub fn measure_thickness_at(\n    sdf: &dyn SdfField,\n    surface_point: Vec3Fix,\n    outward_normal: (f32, f32, f32),\n    config: &ThinWallConfig,\n) -> Result<Option<Fix128>, WalledFieldRefusal> {\n    if let Some(refusal) = crate::sdf_collider::walled_refusal(sdf).filter(|_| false) {' \
    --test analytic_walled_field_entries
probe E17_thickness src/thin_wall.rs thickness_of_no_points_still_refuses_a_wrapper_over_walls \
    $'pub fn analyze_thickness(\n    sdf: &dyn SdfField,\n    surface_points: &[Vec3Fix],\n    config: &ThinWallConfig,\n) -> Result<ThinWallReport, WalledFieldRefusal> {\n    if let Some(refusal) = crate::sdf_collider::walled_refusal(sdf) {' \
    $'pub fn analyze_thickness(\n    sdf: &dyn SdfField,\n    surface_points: &[Vec3Fix],\n    config: &ThinWallConfig,\n) -> Result<ThinWallReport, WalledFieldRefusal> {\n    if let Some(refusal) = crate::sdf_collider::walled_refusal(sdf).filter(|_| false) {' \
    --test analytic_walled_field_entries
probe E18_thickness_grid src/thin_wall.rs analyze_thickness_grid_refuses_a_wrapper_over_walls_before_it_samples \
    $'pub fn analyze_thickness_grid(\n    sdf: &dyn SdfField,\n    aabb_min: Vec3Fix,\n    aabb_max: Vec3Fix,\n    grid_step_mm: Fix128,\n    config: &ThinWallConfig,\n) -> Result<ThinWallReport, WalledFieldRefusal> {\n    if let Some(refusal) = crate::sdf_collider::walled_refusal(sdf) {' \
    $'pub fn analyze_thickness_grid(\n    sdf: &dyn SdfField,\n    aabb_min: Vec3Fix,\n    aabb_max: Vec3Fix,\n    grid_step_mm: Fix128,\n    config: &ThinWallConfig,\n) -> Result<ThinWallReport, WalledFieldRefusal> {\n    if let Some(refusal) = crate::sdf_collider::walled_refusal(sdf).filter(|_| false) {' \
    --test analytic_walled_field_entries
probe E19_road_probe src/vehicle_dynamics/surface.rs a_road_probe_refuses_walls_declared_after_the_road_was_built \
    $'    fn refusal(&self) -> Option<WalledFieldRefusal> {\n        crate::sdf_collider::walled_refusal(self.field)' \
    $'    fn refusal(&self) -> Option<WalledFieldRefusal> {\n        crate::sdf_collider::walled_refusal(self.field).filter(|_| false)' \
    --test analytic_walled_field_entries
probe E20_world_queries src/world_shape_query.rs cast_sphere_refuses_a_world_with_a_walled_sdf \
    $'    pub(crate) fn refuse_walled_sdfs(&self, filter: &RayFilter) -> Result<(), WalledQueryRefusal> {\n        #[cfg(feature = "std")]\n        if filter.include_sdf {\n            for (collider, sdf) in self.sdf_colliders.iter().enumerate() {\n                if let Some(refusal) = crate::sdf_collider::walled_refusal(&*sdf.field) {' \
    $'    pub(crate) fn refuse_walled_sdfs(&self, filter: &RayFilter) -> Result<(), WalledQueryRefusal> {\n        #[cfg(feature = "std")]\n        if filter.include_sdf {\n            for (collider, sdf) in self.sdf_colliders.iter().enumerate() {\n                if let Some(refusal) = crate::sdf_collider::walled_refusal(&*sdf.field).filter(|_| false) {' \
    --test analytic_walled_field_entries
probe E21_step_entry src/solver/participants.rs the_steps_refuse_a_clearance_lowered_after_the_collider_was_added \
    $'        if let Some(e) = self.walled_shape_refusal(dt, contact_h) {' \
    $'        if let Some(e) = self.walled_shape_refusal(dt, contact_h).filter(|_| false) {' \
    --test analytic_walled_step_refusal

probe E22_probe_refusal_swallowed src/vehicle_dynamics/mod.rs a_vehicle_update_refused_by_the_probe_alone_writes_nothing \
    '            hits.push(road.probe(attach, -probe_up, wc.suspension_rest + wc.radius)?);' \
    '            hits.push(road.probe(attach, -probe_up, wc.suspension_rest + wc.radius).unwrap_or(None));' \
    --test analytic_walled_field_entries
probe E23_update_refusal_unread src/vehicle_dynamics/mod.rs a_vehicle_update_over_a_road_that_says_it_refuses_writes_nothing \
    $'        if let Some(refusal) = road.refusal() {\n            return Err(refusal);\n        }\n        let probe_up' \
    $'        let probe_up' \
    --test analytic_walled_field_entries
probe E24_apply_inside_probe_loop src/vehicle_dynamics/scenario.rs a_scenario_frame_whose_second_vehicle_is_refused_writes_no_vehicle \
    $'        let mut grounds = Vec::with_capacity(self.vehicles.len());\n        for v in &self.vehicles {' \
    $'        let mut grounds = Vec::with_capacity(self.vehicles.len());\n        for k in 0..self.vehicles.len() {\n            let v = &self.vehicles[k];\n            let chassis = &self.world.bodies[v.body];\n            let g = v.vehicle.probe_ground(chassis, &self.road, self.dt).map_err(walled)?;\n            let env = Environment { condition: &self.condition, wind: self.wind.as_ref(), time: self.time };\n            let body = self.vehicles[k].body;\n            if let Some(g) = g {\n                self.vehicles[k].vehicle.apply_ground(&mut self.world.bodies[body], g, &env, self.dt);\n            }\n        }\n        for v in &self.vehicles {' \
    --test analytic_walled_field_entries
probe E25_frame_road_check_dropped src/vehicle_dynamics/scenario.rs a_scenario_frame_with_no_vehicle_still_refuses_a_walled_road \
    $'        match self.road.refusal() {\n            Some(refusal) => Err(crate::world_participant::StepError::WalledRoad { refusal }),\n            None => Ok(()),\n        }' \
    $'        Ok(())' \
    --test analytic_walled_field_entries
probe E26_no_clearance_collapsed src/sdf_collider.rs a_clearance_of_zero_is_no_clearance_even_for_a_point \
    '        Some(WalledFieldRefusal::NoClearance { clearance })' \
    '        Some(WalledFieldRefusal::ReachOverClearance { reach, clearance })' \
    --test analytic_walled_field_entries
probe E27_reach_boundary_strict src/sdf_collider.rs a_reach_equal_to_the_clearance_is_accepted \
    $'    } else if reach <= clearance {\n        None' \
    $'    } else if reach < clearance {\n        None' \
    --test analytic_walled_field_entries
probe E28_mpm2d_walls_reread src/mpm2d.rs walls_from_a_field_with_walls_are_refused_without_clearance \
    '                    refused.set(token.read(sdf, 1.0, 0.0).err());' \
    '                    let _ = &token;' \
    --features mpm2d --test analytic_mpm2d_walls
probe E28b_mpm2d_walls_entry src/mpm2d.rs walls_with_no_clearance_are_refused_before_a_bad_friction \
    $'            crate::sdf_collider::checked_reach(sdf, 1.0, 0.0).map_err(Mpm2dError::WalledField)?;' \
    $'            crate::sdf_collider::checked_reach(sdf, 1.0, 0.0).or_else(|_| crate::sdf_collider::checked_reach(&crate::sdf_collider::ClosureSdf::new(|_, _, _| 0.0, |_, _, _| (0.0, 1.0, 0.0)), 1.0, 0.0)).map_err(Mpm2dError::WalledField)?;' \
    --features mpm2d --test analytic_mpm2d_walls
probe E28c_mpm2d_walls_not_put_back src/mpm2d.rs walls_from_a_field_with_walls_are_refused_without_clearance \
    '                self.walls = kept;' \
    '                let _ = kept;' \
    --features mpm2d --test analytic_mpm2d_walls

if [ "$count" != 29 ]; then
    echo "MUT-COUNT|$count of 29"
    fail=1
fi
exit "$fail"
