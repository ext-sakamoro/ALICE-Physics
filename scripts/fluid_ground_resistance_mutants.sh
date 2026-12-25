#!/usr/bin/env bash
# One mutation of the ground resistance of the particle fluid (src/fluid.rs) at a time, each run
# through scripts/mutant_probe.py against the test of tests/analytic_fluid_ground_resistance.rs it
# must turn red (filter = the exact test name, with a base run first).
# Prints one line per mutation, `MUT|<name>|<test>|exit=<code>|<verdict>|<probe line>`, and exits
# 0 only when every one is KILLED. Run from the repository root on a clean tree:
#
#   bash scripts/fluid_ground_resistance_mutants.sh
#
# Author: Moroya Sakamoto
set -u
cd "$(dirname "$0")/.." || exit 9
F=src/fluid.rs
SUITE=analytic_fluid_ground_resistance
if [ -n "$(git status --porcelain -- "$F" "tests/$SUITE.rs")" ]; then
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
count=0
probe() { # name test from to [the panic text the kill must carry]
    local expect=()
    [ -n "${5:-}" ] && expect=(--expect "$5")
    python3 scripts/mutant_probe.py --file "$F" --from "$3" --to "$4" --base ${expect[@]+"${expect[@]}"} \
        -- --locked --profile ci-test --test "$SUITE" "$2" -- --exact > "/tmp/mut-$1.log" 2>&1
    local rc=$?
    echo "MUT|$1|$SUITE::$2|exit=$rc|$(verdict "$rc")|$(cat "/tmp/mut-$1.log")"
    count=$((count + 1))
    [ "$rc" = 0 ] || fail=1
}

probe V9_each_particle_by_itself every_particle_of_a_body_gets_the_change_worked_out_from_its_push '                let change = changes[piece];
' '                let alone = carried_share(-forces[i], g.and_then(|g| m.checked_mul(g)));
                let change = alone.map_or(Vec3Fix::ZERO, |(normal, load)| {
                    let slip = self.velocities[i] - self.bodies[k].surface_velocity(self.positions[i]);
                    -((slip - normal * slip.dot(normal)) * resistance.share(dt, load))
                });
                let _ = changes[piece];
'
probe L1_load_not_bounded a_body_follows_its_pushes_and_never_goes_less_than_v_over_k '    let load = if most >= weight {
        Fix128::ONE
    } else {
        (most / weight * length).min(Fix128::ONE)
    };' '    let load = most / weight * length;'
probe L2_share_not_bounded a_share_above_one_stops_and_does_not_turn_round '            Some(share) if share < Fix128::ONE => share,
            _ => Fix128::ONE,' '            Some(share) => share,
            _ => Fix128::ONE,'
probe L3_share_wraps a_share_above_one_stops_and_does_not_turn_round 'match self.0.checked_mul(dt).and_then(|s| s.checked_mul(load)) {' 'match Some(self.0 * dt * load) {'
probe L4_weight_without_the_number every_particle_of_a_body_gets_the_change_worked_out_from_its_push '(m * size).checked_mul(g)' 'm.checked_mul(g)'
probe L5_weight_of_all every_piece_is_slowed_by_itself_and_what_flies_is_not '(m * size).checked_mul(g)' '(m * Fix128::from_int(piece_of.len() as i64)).checked_mul(g)'
probe L6_push_with_the_friction a_point_on_a_slope_comes_to_the_closed_speed '            carried = self.carried_by_resisting_solids();
            // 4c. Friction, bounded by the whole push of the density map and the contact. Its
            //     shift may leave a hollow surface: the contact puts such a centre back
            if self.apply_body_friction(dt, inv_dt) {
                self.resolve_body_contacts(inv_dt);
            }
' '            if self.apply_body_friction(dt, inv_dt) {
                self.resolve_body_contacts(inv_dt);
            }
            carried = self.carried_by_resisting_solids();
'
probe L7_push_before_the_contact a_point_loses_the_share_of_every_substep_and_goes_the_way_of_any_width '            self.resolve_body_contacts(inv_dt);
            carried = self.carried_by_resisting_solids();
' '            carried = self.carried_by_resisting_solids();
            self.resolve_body_contacts(inv_dt);
'
probe L8_one_push_left_out every_particle_of_a_body_gets_the_change_worked_out_from_its_push 'for (&piece, on_solid) in piece_of.iter().zip(forces) {' 'for (&piece, on_solid) in piece_of.iter().zip(forces).skip(1) {'
probe L9_pushes_to_one_piece every_piece_is_slowed_by_itself_and_what_flies_is_not 'pushes[piece] = pushes[piece] - *on_solid;' 'pushes[piece * 0] = pushes[piece * 0] - *on_solid;'
probe V1_along_the_push_too every_particle_of_a_body_gets_the_change_worked_out_from_its_push 'let along = slip - normal * slip.dot(normal);' 'let along = slip;'
probe V2_ground_stands_still the_ground_takes_a_body_along_and_a_turning_one_by_its_speed_at_the_body 'let slip = over(sum.velocity, size) - self.bodies[k].surface_velocity(middle);' 'let slip = over(sum.velocity, size);'
probe V3_ground_read_at_its_origin the_ground_takes_a_body_along_and_a_turning_one_by_its_speed_at_the_body 'self.bodies[k].surface_velocity(middle);' 'self.bodies[k].surface_velocity(origin);'
probe V4_driven_on a_point_loses_the_share_of_every_substep_and_goes_the_way_of_any_width 'let change = -(along * resistance.share(dt, load));' 'let change = along * resistance.share(dt, load);'
probe V5_whole_step_for_the_substep a_point_loses_the_share_of_every_substep_and_goes_the_way_of_any_width 'self.apply_ground_resistance(dt, inv_dt, &carried, pieces);' 'self.apply_ground_resistance(
                dt * Fix128::from_int(self.config.substeps as i64),
                inv_dt,
                &carried,
                pieces,
            );'
probe V6_half_for_the_first every_particle_of_a_body_gets_the_change_worked_out_from_its_push '                    self.velocities[i] = self.velocities[i] + change;
                    let slot' '                    self.velocities[i] =
                        self.velocities[i] + if i == 0 { change * Fix128::from_ratio(1, 2) } else { change };
                    let slot'
probe V7_places_moved every_particle_of_a_body_gets_the_change_worked_out_from_its_push '                    self.velocities[i] = self.velocities[i] + change;
                    let slot' '                    self.velocities[i] = self.velocities[i] + change;
                    self.positions[i] = self.positions[i] + change * dt;
                    let slot'
probe V8_only_the_carried_ones every_particle_of_a_body_gets_the_change_worked_out_from_its_push '                if change != Vec3Fix::ZERO {
                    self.velocities[i]' '                if change != Vec3Fix::ZERO && forces[i] != Vec3Fix::ZERO {
                    self.velocities[i]'
probe B1_impulse_turned_round the_ledgers_close_with_a_turning_ground 'self.ground_drags[k].impulse = self.ground_drags[k].impulse - given;' 'self.ground_drags[k].impulse = self.ground_drags[k].impulse + given;'
probe B2_not_in_the_force_of_the_solid the_ledgers_close_with_a_turning_ground '            self.body_forces[k] = self.body_forces[k] - on_fluid;' ''
probe B3_not_in_the_force_on_the_fluid the_ledgers_close_with_a_turning_ground '            self.boundary_force = self.boundary_force + on_fluid;
            self.body_forces[k] = self.body_forces[k] - on_fluid;' '            self.body_forces[k] = self.body_forces[k] - on_fluid;'
probe B4_not_in_the_forces_of_the_particles the_ledgers_close_with_a_turning_ground 'self.body_particle_forces[slot] - change * m * inv_dt;' 'self.body_particle_forces[slot];'
probe B5_impulses_summed_before the_ledgers_close_with_a_turning_ground '            mark = self.add_stage(mark, |m| &mut m.contacts);
        }
        self.accumulate_impulses(dt);
' '            mark = self.add_stage(mark, |m| &mut m.contacts);
            self.accumulate_impulses(dt);
        }
        self.accumulate_impulses(dt);
'
probe B6_no_angular_impulse the_ledgers_close_with_a_turning_ground 'self.body_angular_impulses[k] - (middle - origin).cross(given);' 'self.body_angular_impulses[k];'
probe B7_under_the_viscosity the_ledgers_close_with_a_turning_ground '            self.apply_ground_resistance(dt, inv_dt, &carried, pieces);
            mark = self.add_stage(mark, |m| &mut m.contacts);' '            self.apply_ground_resistance(dt, inv_dt, &carried, pieces);
            mark = self.add_stage(mark, |m| &mut m.viscosity);'
probe O1_run_at_zero off_or_on_a_solid_that_is_never_touched_no_bit_changes '            if body.resistance() == GroundResistance::NONE {
                continue;
            }
' ''
probe O2_setter_of_the_next edges '        self.bodies.get_mut(k).is_some_and(|b| {
            b.set_resistance(resistance);' '        self.bodies.get_mut(k + 1).is_some_and(|b| {
            b.set_resistance(resistance);'
probe O3_counted_without_a_push off_or_on_a_solid_that_is_never_touched_no_bit_changes '            if forces.iter().any(|f| *f != Vec3Fix::ZERO) {
                carried' '            if !forces.is_empty() {
                carried'
probe P1_the_radius_connects the_kernel_radius_itself_does_not_connect 'if b < i && r_sq < h_sq {' 'if b < i && r_sq <= h_sq {'
probe P2_the_radius_connects_on_request the_kernel_radius_itself_does_not_connect 'd.y.abs() < h && d.z.abs() < h && d.length_squared() < h_sq' 'd.y.abs() < h && d.z.abs() < h && d.length_squared() <= h_sq'
probe P4_one_pair_not_joined the_order_of_the_particles_does_not_matter 'if b < i && r_sq < h_sq {' 'if b < i && b != 2 && r_sq < h_sq {'
probe P5_no_build_without_a_reader a_body_is_one_piece_without_any_term_and_without_iterations 'if read || pieces.is_some() || self.config.iterations == 0 {' 'if read {'
probe P6_the_last_substep_only a_step_reports_the_most_pieces_of_its_substeps 'Some(self.pieces.map_or(count, |most| most.max(count)));' 'Some(count);'
probe P7_the_latest_of_the_largest of_two_largest_pieces_the_first_gives_the_loaded_time '(0..count).rev().max_by_key' '(0..count).max_by_key'
probe P8_the_time_of_every_piece every_piece_is_slowed_by_itself_and_what_flies_is_not 'if Some(piece) == largest {' 'if largest.is_some() {'
probe P9_joined_to_the_higher the_order_of_the_particles_does_not_matter 'self.lower[a.max(b)] = a.min(b);' 'self.lower[a.min(b)] = a.max(b);'
probe P10_no_copies_on_request a_boundary_particle_joins_nothing_and_a_periodic_face_does '                            copies.push(copy);' ''
probe P11_every_pair_on_request a_pair_across_a_diagonal_is_measured_by_its_length 'd.y.abs() < h && d.z.abs() < h && d.length_squared() < h_sq' 'd.y.abs() < h && d.z.abs() < h'
probe E1_share_three_times parting_and_meeting_adds_no_energy 'let change = -(along * resistance.share(dt, load));' 'let change = -(along * resistance.share(dt * Fix128::from_int(3), load));'
probe E2_mean_by_the_inverse one_piece_has_the_bytes_of_the_plain_mean 'let slip = over(sum.velocity, size) - self' 'let slip = sum.velocity * (Fix128::ONE / size) - self'
probe E3_mean_of_all_pieces every_piece_is_slowed_by_itself_and_what_flies_is_not 'let slip = over(sum.velocity, size) - self' 'let slip = over(sum_of(&self.velocities), Fix128::from_int(piece_of.len() as i64)) - self'
probe E4_mean_of_the_touching every_particle_of_a_body_gets_the_change_worked_out_from_its_push 'let slip = over(sum.velocity, size) - self' 'let slip = {
                    let (mut all, mut number) = (Vec3Fix::ZERO, 0_i64);
                    for (i, f) in forces.iter().enumerate() {
                        if piece_of[i] == piece && *f != Vec3Fix::ZERO {
                            all = all + self.velocities[i];
                            number += 1;
                        }
                    }
                    over(all, Fix128::from_int(number))
                } - self'
probe E5_shares_of_the_speed_before_either two_solids_that_both_carry_a_body_take_their_shares_one_after_the_other '                sum.velocity = sum.velocity + summed;
' ''
probe E6_sum_where_the_mean_belongs one_piece_has_the_bytes_of_the_plain_mean '    if count == Fix128::ONE {' '    if count >= Fix128::ONE {'
probe L10_load_of_the_substep_before a_body_follows_its_pushes_and_never_goes_less_than_v_over_k '            carried = self.carried_by_resisting_solids();
' '            carried = {
                std::thread_local! {
                    static LAST: std::cell::RefCell<Vec<(usize, Vec<Vec3Fix>)>> =
                        const { std::cell::RefCell::new(Vec::new()) };
                }
                let now = self.carried_by_resisting_solids();
                LAST.with(|last| last.replace(now))
            };
'
probe L11_nothing_from_a_refused_solid a_refused_solid_slows_by_the_pushes_it_still_gives '            if body.resistance() == GroundResistance::NONE {
                continue;' '            if body.resistance() == GroundResistance::NONE || self.body_tokens[k].is_none() {
                continue;'
# from the contact to the viscosity, with the pairs taken at the places before the contact
stage=$(sed -n '/^        let carried;$/,/^        self.apply_viscosity(pieces.as_mut());$/p' "$F")
kept='        let places;
        #[cfg(feature = "std")]
        let carried;'
early=${stage/"        let carried;"/"$kept"}
kept='            places = self.positions.clone();
            self.resolve_body_contacts(inv_dt);'
early=${early/"            self.resolve_body_contacts(inv_dt);"/"$kept"}
kept='        if let Some(pieces) = pieces.as_mut() {
            let h = self.config.kernel_radius;
            for i in 0..n {
                for j in 0..i {
                    if (places[i] - places[j]).length_squared() < h * h {
                        pieces.join(i, j);
                    }
                }
            }
        }
        self.apply_viscosity(None);'
early=${early/"        self.apply_viscosity(pieces.as_mut());"/"$kept"}
probe P12_pairs_before_the_contact the_pairs_are_those_after_the_contact "$stage" "$early"

echo "MUTATIONS $count"
[ "$count" = 47 ] || fail=1
exit "$fail"
