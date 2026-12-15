#!/usr/bin/env bash
# One mutation of the water resident (src/fluid_participant.rs), of the step's impulse sums
# in the fluid (src/fluid.rs) and of the world's stable-id lookup
# (src/world_participant.rs), each run through scripts/mutant_probe.py against the test it
# must turn red (filter = the exact test name, with a base run first). Prints one line per
# mutation:
#
#   MUT|<name>|<test>|exit=<code>|<KILLED|SURVIVED|UNVIABLE|NOTHING|BAD_MUTATION|BASE_FAILED|NOT_RESTORED|KILLED_BY_OTHER_PANIC>|<probe line>
#
# and exits 0 only when every mutation is KILLED, except the rows run by `survives`, which
# must read SURVIVED (a named finding: a KILLED there means the finding changed, so the row
# must be read again). Run from the repository root on a clean
# tree (the probe restores each file from its own copy):
#
#   bash scripts/fluid_resident_mutants.sh
#
# Author: Moroya Sakamoto
set -u
cd "$(dirname "$0")/.." || exit 9
if [ -n "$(git status --porcelain -- src/fluid.rs src/fluid_participant.rs src/world_participant.rs tests/analytic_fluid_resident.rs tests/analytic_fluid_damping_rate.rs tests/analytic_fluid_pbf_density.rs tests/analytic_fluid_sdf_body.rs)" ]; then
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
probe() { # name file test from to [the oracle's own panic text, which the kill must carry]
    local expect=()
    [ -n "${6:-}" ] && expect=(--expect "$6")
    python3 scripts/mutant_probe.py --file "$2" --from "$4" --to "$5" --base ${expect[@]+"${expect[@]}"} \
        -- --locked --profile ci-test --test "${BIN:-analytic_fluid_resident}" "$3" -- --exact > "/tmp/mut-$1.log" 2>&1
    local rc=$?
    echo "MUT|$1|${BIN:-analytic_fluid_resident}::$3|exit=$rc|$(verdict "$rc")|$(cat "/tmp/mut-$1.log")"
    [ "$rc" = 0 ] || fail=1
}
survives() { # name file test from to: a known survivor, kept with its measured reason
    python3 scripts/mutant_probe.py --file "$2" --from "$4" --to "$5" --base \
        -- --locked --profile ci-test --test "${BIN:-analytic_fluid_resident}" "$3" -- --exact > "/tmp/mut-$1.log" 2>&1
    local rc=$?
    local v; v=$(verdict "$rc"); [ "$rc" = 2 ] && v=SURVIVED_AS_RECORDED
    echo "MUT|$1|${BIN:-analytic_fluid_resident}::$3|exit=$rc|$v|$(cat "/tmp/mut-$1.log")"
    [ "$rc" = 2 ] || fail=1
}
R=src/fluid_participant.rs
F=src/fluid.rs
PARITY=a_static_coupled_solid_steps_as_with_sdf_body_bit_for_bit
LEDGER=the_momentum_ledger_closes_over_a_dropped_body_without_damping
TERMS=the_momentum_ledger_carries_damping_and_vorticity
RENUMBER=a_coupled_body_keeps_its_coupling_when_another_body_is_removed

# (f) the last fluid substep's force is staged instead of the impulse over h divided by h
probe F1_last_substep_force "$R" "$LEDGER" '            ctx.add_force(i, j * inv_h)' \
    '            ctx.add_force(i, self.fluid.body_forces()[k])'
# the body is not pushed at all
probe F2_force_not_staged "$R" "$LEDGER" '            ctx.add_force(i, j * inv_h)' '            ctx.add_force(i, Vec3Fix::ZERO)'
# the fluid keeps only the last substep's impulse
probe F3_impulse_last_substep "$F" "$LEDGER" \
    '            self.body_impulses[k] = self.body_impulses[k] + self.body_forces[k] * dt;' \
    '            self.body_impulses[k] = self.body_forces[k] * dt;'
# the walls' impulse keeps only the last wall particle
probe F4_wall_impulse_last "$F" "$LEDGER" '            self.wall_impulse = self.wall_impulse + *f * dt;' \
    '            self.wall_impulse = *f * dt;'
# (g) the damping: each against the closed form through the resident
B=analytic_fluid_damping_rate
CLOSED=the_resident_damps_as_the_closed_form
DIRECT=the_velocity_decays_as_the_closed_form_at_any_step_rate
# the rate read as a loss per step call (what it was before it was a rate)
probe G1_damping_per_call "$F" "$CLOSED" '        (-(self.0 * dt)).exp()' \
    '        (-(self.0 * Fix128::from_ratio(1, 60))).exp()'
BIN=$B probe G1b_damping_per_call_direct "$F" "$DIRECT" '        (-(self.0 * dt)).exp()' \
    '        (-(self.0 * Fix128::from_ratio(1, 60))).exp()'
# not applied
probe G2_damping_dropped "$F" "$CLOSED" '            *v = *v * d;' \
    '            let _ = d;'
# the sign of the exponent
probe G3_sign_flipped "$F" "$CLOSED" '        (-(self.0 * dt)).exp()' \
    '        (self.0 * dt).exp()'
# the width left out
probe G4_dt_left_out "$F" "$CLOSED" '        (-(self.0 * dt)).exp()' \
    '        { let _ = dt; (-self.0).exp() }'
# applied a second time by the resident
probe G5_damped_twice "$R" "$CLOSED" '        let after = sum_velocities(&self.fluid);' \
    '        let again = self.fluid.config.damping_rate.kept_over(h);
        for v in &mut self.fluid.velocities {
            *v = *v * again;
        }
        let after = sum_velocities(&self.fluid);'
# the first order of the exponential
probe G6_first_order "$F" "$CLOSED" '        (-(self.0 * dt)).exp()' \
    '        Fix128::ONE - self.0 * dt'
# the stage sum of the damping dropped
BIN=$B probe G7_stage_dropped "$F" the_damping_stage_is_the_change_of_the_velocities '        self.add_stage(before, |m| &mut m.damping);' \
    '        let _ = before;'
# a default that damps
BIN=$B probe G8_default_damps "$F" the_default_config_does_not_damp '            damping_rate: DampingRate::NONE,
            viscosity: Fix128::from_ratio(3, 10),' \
    '            damping_rate: DampingRate(Fix128::ONE),
            viscosity: Fix128::from_ratio(3, 10),'
# a negative rate built
BIN=$B probe G9_negative_rate "$F" a_negative_rate_is_refused '        if per_second < Fix128::ZERO {' \
    '        if per_second < -Fix128::ONE {'
# the state version left at 2
probe G10_state_version "$R" an_older_state_version_is_refused 'const STATE_VERSION: u32 = 3;' \
    'const STATE_VERSION: u32 = 2;'
# the rate missing from the digest
probe G11_rate_not_in_digest "$R" a_state_of_another_damping_rate_is_refused '            c.damping_rate.per_second(),' \
    ''
# every velocity 5 % too large after each substep's constraint. Known survivor: the column's
# energy gained after 5 s is -0.0130 J under this mutation against -0.0232 J unmutated, both
# under the derived bound of 3.80 J (M g H e_all / 2, e_all = 0.0075); the scheme's dissipation
# outweighs the gain and has no derived lower bound (fluid MODEL, known gap: dissipation floor)
BIN=analytic_fluid_pbf_density survives E1_velocity_scaled_up "$F" \
    an_undamped_column_gains_no_energy_over_ten_seconds \
    '            self.velocities[i] = (self.predicted[i] - self.positions[i]) * inv_dt;' \
    '            self.velocities[i] = (self.predicted[i] - self.positions[i]) * inv_dt * Fix128::from_ratio(21, 20);'
# every velocity 10 % too large: the smallest scale of the measured sweep (21/20, 11/10, 6/5,
# 3/2) that the column test kills; the column blows up at frame 460 and KE exceeds the energy
# released (measured 2026-12-16)
BIN=analytic_fluid_pbf_density probe E3_velocity_scaled_up_tenth "$F" \
    an_undamped_column_gains_no_energy_over_ten_seconds \
    '            self.velocities[i] = (self.predicted[i] - self.positions[i]) * inv_dt;' \
    '            self.velocities[i] = (self.predicted[i] - self.positions[i]) * inv_dt * Fix128::from_ratio(11, 10);' \
    "exceeds the energy released"
# one starting lattice read 10 % low (the x shift): the mean over the four placements moves by
# 2.5 %, past the 1.9 % its measured mean (0.969) keeps from the 5 % line
BIN=analytic_fluid_sdf_body probe E2_one_placement_biased tests/analytic_fluid_sdf_body.rs \
    the_mean_over_four_starting_lattices_feels_archimedes \
    '        ratio: fy / closed,' \
    '        ratio: fy / closed * if p.stored.shift == [1, 0, 0] { 0.9 } else { 1.0 },' \
    "mean over the placements"
# the boundary map's cell volume read 6 % low (a source change of the solid's push): the mean
# over the four placements falls to 0.916 (measured 2026-12-16), checked before the pinned end
# states, so the mean gate is what fails
BIN=analytic_fluid_sdf_body probe E4_map_volume_low src/fluid_boundary_map.rs \
    the_mean_over_four_starting_lattices_feels_archimedes \
    '        let dv = step * step * step * rest_density;' \
    '        let dv = step * step * step * rest_density * Fix128::from_ratio(94, 100);' \
    "mean over the placements"
# (h) vorticity confinement left out of the ledger
probe H1_vorticity_not_a_term "$R" "$TERMS" '            vorticity: stages.vorticity * m,' \
    '            vorticity: Vec3Fix::ZERO,'
# the damping term left out of the ledger
probe H2_damping_not_a_term "$R" "$TERMS" '            damping: stages.damping * m,' \
    '            damping: Vec3Fix::ZERO,'
# the coupled body found by its id read as an index (true only until a body is removed)
probe I1_id_as_index "$R" "$RENUMBER" '                ctx.body_index_of(id)' \
    '                usize::try_from(id).ok().filter(|&i| i < ctx.bodies().len())'
# the world passes no stable ids to its participants
probe I2_ids_not_passed src/world_participant.rs "$RENUMBER" \
    '                    .with_body_stable_ids(world.stable_ids);' \
    '                    .with_body_stable_ids(&[]);'

# (i) the contact normal of a turned body read in the world frame (not turned by its rotation)
probe I3_contact_normal_world_frame "$F" a_turned_static_solid_keeps_the_water_out \
    '    let normal = frame.to_world(sdf.local_normal_to_world(nx, ny, nz));' \
    '    let normal = sdf.local_normal_to_world(nx, ny, nz);'

# the torque on a coupled body left out
ANGULAR=angular_momentum_about_the_origin_is_kept_with_a_turned_off_centre_body
probe T1_torque_zeroed "$R" "$ANGULAR" '            ctx.add_torque(i, l * inv_h)' '            ctx.add_torque(i, Vec3Fix::ZERO)' \
    "angular momentum residual over its bound"
# the torque taken about the world origin instead of the body's centre
probe T2_arm_about_origin "$F" "$ANGULAR" '                    torque = torque + (*x - origin).cross(f);' \
    '                    torque = torque + (*x).cross(f);' \
    "angular momentum residual over its bound"

# the density corrections' torque with the particles after the substep (x_{k+1}, here the
# predicted positions) instead of where the substep started
probe A1_density_arm_after_substep "$F" "$ANGULAR" \
    '            for (i, x) in self.positions.iter().enumerate() {' \
    '            for (i, x) in self.predicted.iter().enumerate() {' \
    "angular momentum residual over its bound"

# the contact push's arm before vs after its projection is not a mutant: the projection's
# move and the velocity change are both along the contact normal, so their cross product is 0
# the projection's jump left out of the ledger
probe A3_jump_not_a_term "$R" "$ANGULAR" '            contact_jump: self.fluid.contact_jump(),' \
    '            contact_jump: Vec3Fix::ZERO,' \
    "angular momentum residual over its bound"

# no buoyancy: the body is not pushed by the water (oracle 11)
probe F5_no_buoyancy "$R" a_box_floats_at_the_archimedes_height '            ctx.add_force(i, j * inv_h)' \
    '            ctx.add_force(i, Vec3Fix::ZERO)'

# the water's own pair term left out of the ledger
probe A4_pair_term_not_a_term "$R" "$ANGULAR" '            pair_angular: self.fluid.pair_angular(),' \
    '            pair_angular: Vec3Fix::ZERO,' \
    "angular momentum residual over its bound"

# the contact push not credited to the body's angular impulse
probe A5_contact_torque_dropped "$F" "$ANGULAR" \
    '                            *l = *l - (self.positions[i] - origin).cross(dv * m);' \
    '                            *l = *l - Vec3Fix::ZERO;' \
    "angular momentum residual over its bound"
# the torque dropped while the ledger's impulse to the bodies is inflated a trillionfold: the
# bound is scaled from the body's state, so the inflated term must not widen it
probe A6_torque_dropped_to_bodies_inflated "$R" "$ANGULAR" '            ctx.add_torque(i, l * inv_h)' \
    '            { to_bodies = to_bodies * Fix128::from_int(1_000_000_000_000); } ctx.add_torque(i, Vec3Fix::ZERO)' \
    "angular momentum residual over its bound"

exit "$fail"
