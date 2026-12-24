#!/usr/bin/env bash
# One mutation of the friction between the particle fluid and its solids (src/fluid.rs), each
# run through scripts/mutant_probe.py against the test of tests/analytic_fluid_friction.rs it
# must turn red, and of the entry for the stored states of 8.0.0 (src/semantics.rs), against
# tests/world_snapshot_xv_b79b260a.rs and tests/physics_semantics_id.rs (filter = the exact test name, with a base run first). Prints one line per
# mutation, `MUT|<name>|<test>|exit=<code>|<verdict>|<probe line>`, and exits 0 only when every
# one is KILLED. Run from the repository root on a clean tree:
#
#   bash scripts/fluid_friction_mutants.sh
#
# Author: Moroya Sakamoto
set -u
cd "$(dirname "$0")/.." || exit 9
if [ -n "$(git status --porcelain -- src/fluid.rs src/fluid_boundary_map.rs src/semantics.rs tests/analytic_fluid_friction.rs tests/world_snapshot_xv_b79b260a.rs tests/physics_semantics_id.rs)" ]; then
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
        -- --locked --profile ci-test --test "$SUITE" "$3" -- --exact > "/tmp/mut-$1.log" 2>&1
    local rc=$?
    echo "MUT|$1|$SUITE::$3|exit=$rc|$(verdict "$rc")|$(cat "/tmp/mut-$1.log")"
    [ "$rc" = 0 ] || fail=1
}
SUITE=analytic_fluid_friction
F=src/fluid.rs
STOPS=a_point_on_level_ground_stops_after_the_coulomb_distance
SLOPE=a_point_on_a_slope_above_the_friction_angle_slides_at_the_closed_form
STAYS=a_point_on_a_slope_below_the_friction_angle_stays
BELT=a_moving_floor_takes_a_point_along_and_not_faster
LAYER=a_sliding_layer_is_slowed_by_mu_times_the_whole_normal_push
LEDGER=momentum_and_angular_momentum_close_with_the_solids
HOLLOW=a_point_racing_round_a_hollow_ball_is_never_left_inside_the_wall
DEGENERATE=degenerate_coefficients_and_solids
SUBSTEPS=a_step_of_three_substeps_sums_the_friction_of_all
TURNTABLE=a_turntable_drags_along_omega_cross_r_and_takes_the_torque_about_its_centre

# the normal push from the contact alone, and from the density map alone
probe N1_contact_only "$F" "$LAYER" '            self.resolve_body_contacts(inv_dt);
            // 4c.' '            self.body_particle_forces.fill(Vec3Fix::ZERO);
            self.resolve_body_contacts(inv_dt);
            // 4c.'
probe N2_map_only "$F" "$STOPS" '                            *f = *f - push;' '                            *f = *f - Vec3Fix::ZERO;'
# a fixed upward normal in place of the solid's own
probe N3_fixed_normal "$F" "$SLOPE" '                let push = -(on_solid.dot(n) * speed_per_force);' \
    '                let n = Vec3Fix::new(n.x - n.x, Fix128::ONE, Fix128::ZERO);
                let push = -(on_solid.dot(n) * speed_per_force);'
probe V1_position_left "$F" "$STAYS" '                self.positions[i] = x + shift;' '                self.positions[i] = x;'
probe V2_velocity_left "$F" "$STOPS" '                self.velocities[i] = v;
                moved = true;' '                moved = true;'
probe V3_mu_doubled "$F" "$STOPS" '                let bound = mu * push;' '                let bound = mu * push * Fix128::from_int(2);'
probe V4_clamp_removed "$F" "$DEGENERATE" '                let dv = if bound >= speed {' '                let dv = if bound < Fix128::ZERO {'
probe V5_solid_velocity_ignored "$F" "$BELT" '                let slip = self.velocities[i] - self.bodies[k].surface_velocity(x);' \
    '                let slip = self.velocities[i];'
probe L1_no_reaction "$F" "$LEDGER" '                *f = *f - on_fluid;
            }
        }
        moved' '                *f = *f - Vec3Fix::ZERO;
            }
        }
        moved'
probe L2_no_torque "$F" "$LEDGER" '                    *l = *l - (x - origin).cross(given);' '                    *l = *l - (x - origin).cross(Vec3Fix::ZERO);'
probe L3_boundary_force_left_out "$F" "$LEDGER" '            self.boundary_force = self.boundary_force + on_fluid;
            if let Some(f) = self.body_forces.get_mut(k) {
                *f = *f - on_fluid;
            }
        }
        moved' '            if let Some(f) = self.body_forces.get_mut(k) {
                *f = *f - on_fluid;
            }
        }
        moved'
probe L4_jump_left_out "$F" "$LEDGER" '                self.contact_jump = self.contact_jump + shift.cross(v) * m;' ''
# only the last substep reported, a turning solid read as a shifting one, the torque about the
# world origin
probe S1_last_substep_only "$F" "$SUBSTEPS" '        let speed_per_force = dt / m;' '        self.body_frictions.fill(BodyFriction::ZERO);
        let speed_per_force = dt / m;'
probe R1_rotation_left_out src/fluid_boundary_map.rs "$TURNTABLE" '.map_or(Vec3Fix::ZERO, |f| f.point_velocity(p))' '.map_or(Vec3Fix::ZERO, |f| f.velocity + p - p)'
probe L5_torque_about_the_world_origin "$F" "$TURNTABLE" '                    *l = *l - (x - origin).cross(given);' '                    *l = *l - (x - origin + origin).cross(given);'
# the impulses summed before the friction instead of after it
probe W1_credited_after_the_sum "$F" "$LEDGER" '            if self.apply_body_friction(dt, inv_dt) {
                self.resolve_body_contacts(inv_dt);
            }
        }' '            self.accumulate_impulses(dt);
            self.body_forces.fill(Vec3Fix::ZERO);
            if self.apply_body_friction(dt, inv_dt) {
                self.resolve_body_contacts(inv_dt);
            }
            self.body_forces.fill(Vec3Fix::ZERO);
        }'
probe W2_call_removed "$F" "$STOPS" '            if self.apply_body_friction(dt, inv_dt) {' '            if dt < Fix128::ZERO && self.apply_body_friction(dt, inv_dt) {'
probe W3_no_contact_after "$F" "$HOLLOW" '            if self.apply_body_friction(dt, inv_dt) {' '            if self.apply_body_friction(dt, inv_dt) && dt < Fix128::ZERO {'

# the stored states of 8.0.0: the entry changed in its last digit, and the contact of the fluid
# left out of a step (the comparison reaches what the friction changed)
SUITE=world_snapshot_xv_b79b260a
BITS=a_state_of_8_0_0_steps_here_to_the_bits_8_0_0_stepped_to
probe E1_entry_removed src/semantics.rs "$BITS" '    "b79b260a0c9a76918559f1c127659ac09c7d2f3d9624823b90ebfd45226dadb1",
)];' '    "b79b260a0c9a76918559f1c127659ac09c7d2f3d9624823b90ebfd45226dadb0",
)];'
probe E2_contact_left_out "$F" "$BITS" '            self.resolve_body_contacts(inv_dt);
            // 4c.' '            // 4c.'
# the row that names the oracle: an invented test, a row for another identifier
SUITE=physics_semantics_id
ROWS=every_accepted_earlier_identifier_names_a_test_that_exists
probe E3_invented_test tests/physics_semantics_id.rs "$ROWS" '::a_state_of_8_0_0_steps_here_to_the_bits_8_0_0_stepped_to",' '::a_state_of_8_0_0_that_nobody_wrote",'
probe E4_row_missing tests/physics_semantics_id.rs "$ROWS" '&[(
    "b79b260a0c9a76918559f1c127659ac09c7d2f3d9624823b90ebfd45226dadb1",' '&[(
    "b79b260a0c9a76918559f1c127659ac09c7d2f3d9624823b90ebfd45226dadb0",'

exit "$fail"
