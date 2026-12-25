#!/usr/bin/env bash
# One mutation of the neighbour searches of the particle fluid (src/fluid.rs) at a time, each run
# through scripts/mutant_probe.py against the test of tests/analytic_fluid_pair_balance.rs it must
# turn red (filter = the exact test name, with a base run first). A last build at a wrong place
# must be caught by the scene made for that place: its name is in the panic text asked for.
# Prints one line per mutation, `MUT|<name>|<test>|exit=<code>|<verdict>|<probe line>`, and exits
# 0 only when every one is KILLED. Run from the repository root on a clean tree:
#
#   bash scripts/fluid_pair_balance_mutants.sh
#
# Author: Moroya Sakamoto
set -u
cd "$(dirname "$0")/.." || exit 9
F=src/fluid.rs
SUITE=analytic_fluid_pair_balance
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

VISCOSITY=the_viscosity_sees_a_pair_from_both_sides_after_every_kind_of_crossing
COHESION=the_cohesion_sees_a_pair_from_both_sides_after_every_kind_of_crossing
VORTICITY=the_vorticity_sees_a_pair_from_both_sides_after_every_kind_of_crossing
BODY=the_viscosity_keeps_the_summed_speed_of_a_sliding_body
DENSITY=the_density_sees_a_pair_from_both_sides_with_one_particle_outside_the_period
STAGES=every_stage_sees_a_pair_from_both_sides_with_one_particle_outside_the_period
SHORT=a_place_one_short_period_out_gives_the_bits_of_its_place_inside
MEET=two_particles_on_one_place_share_their_speeds
EARLIER=a_step_never_reads_the_grid_of_an_earlier_step

# the last build: left out, or made too early
BUILD='            self.rebuild_grid();
        }
        // 5.'
NONE='        }
        // 5.'
# from the first contact to the last build
SPAN="$(awk '/^        \/\/ 4b\. Contact/{on=1} on{print} /^        \/\/ 5\. Apply/{exit}' "$F")"
moved() { # the text that gets the build before it
    local from="$1" out="${SPAN/"$BUILD"/"$NONE"}"
    printf '%s' "${out/"$from"/"self.rebuild_grid();
            $from"}"
}
shifted() { # the build between the friction and the contact after it
    local out="${SPAN/"$BUILD"/"$NONE"}"
    printf '%s' "${out/"$FRICTION"/"$SHIFTED"}"
}
CONTACT='self.resolve_body_contacts(inv_dt);
            carried = '
FRICTION='if self.apply_body_friction(dt, inv_dt) {'
# (built whether or not a friction shifted a particle, as the scenes without friction ask)
SHIFTED='let shifted = self.apply_body_friction(dt, inv_dt);
            self.rebuild_grid();
            if shifted {'
HOLD='self.hold_in_tank();'
probe B1_left_out "$VISCOSITY" "$BUILD" "$NONE" 'the last iteration (the tank wall)'
probe B2_before_the_contact "$VISCOSITY" "$SPAN" "$(moved "$CONTACT")" 'the contact: '
probe B3_before_the_friction "$VISCOSITY" "$SPAN" "$(moved "$FRICTION")" 'the shift of the friction'
probe B4_before_the_second_contact "$VISCOSITY" "$SPAN" "$(shifted)" 'the contact after the friction'
probe B5_before_the_tank "$VISCOSITY" "$SPAN" "$(moved "$HOLD")" 'the tank after the contact'
probe B6_left_out_body "$BODY" "$BUILD" "$NONE" 'the summed speed by'
probe C1_viscosity_does_not_ask "$VISCOSITY" '!self.config.viscosity.is_zero()' 'false'
probe C2_cohesion_does_not_ask "$COHESION" '            || !self.config.surface_tension.is_zero()' ''
probe C3_vorticity_does_not_ask "$VORTICITY" '            || !self.config.vorticity_strength.is_zero();' ';'
probe C4_no_iterations_no_build "$EARLIER" ' || self.config.iterations == 0 {' ' {'

# the place a search starts from
probe H1_density_not_shifted "$DENSITY" 'let at = self.home(self.predicted[i]);' 'let at = self.predicted[i];'
probe H2_density_way_not_shifted "$DENSITY" 'let delta = at - self.predicted_point(j);' 'let delta = self.predicted[i] - self.predicted_point(j);'
SEARCH='let at = self.home(self.positions[i]);
            self.grid.query_neighbors_into(at, &mut neighbors_buf);
            let mut '
PLAIN='let at = self.positions[i];
            self.grid.query_neighbors_into(at, &mut neighbors_buf);
            let mut '
probe H3_viscosity_not_shifted "$STAGES" "${SEARCH}sum = " "${PLAIN}sum = " 'Viscosity changes'
probe H4_cohesion_not_shifted "$STAGES" "${SEARCH}force = " "${PLAIN}force = " 'Cohesion changes'
probe H5_curl_not_shifted "$STAGES" "${SEARCH}curl = " "${PLAIN}curl = " 'Vorticity changes'
probe H6_confinement_not_shifted "$STAGES" "${SEARCH}grad_mag_curl = " "${PLAIN}grad_mag_curl = " 'Vorticity changes'
probe H7_viscosity_way_not_shifted "$STAGES" 'let delta = at - self.fluid_point(j);' 'let delta = self.positions[i] - self.fluid_point(j);' 'Viscosity changes'
probe H8_first_axis_only "$DENSITY" '        for (axis, range) in self.config.periodic.iter().enumerate() {
            let Some(range) = *range else { continue };
            let l = ' '        for (axis, range) in self.config.periodic.iter().enumerate().take(1) {
            let Some(range) = *range else { continue };
            let l = '

# the particle itself, known by its index or by standing at distance 0
probe I1_density_by_index "$SHORT" '                    if !r_sq.is_zero() {' '                    if j != i && !r_sq.is_zero() {'
probe I2_cohesion_by_index "$SHORT" '                if self.entry_base(j) >= n {' '                if i == j || self.entry_base(j) >= n {'
probe I3_viscosity_by_distance "$MEET" '                let w = poly6(r_sq, h);
                sum = ' '                if r_sq.is_zero() {
                    continue;
                }
                let w = poly6(r_sq, h);
                sum = '
probe I4_confinement_by_index "$SHORT" '                let grad_w = spiky_grad(r, h) * vol;' '                if i == j {
                    continue;
                }
                let grad_w = spiky_grad(r, h) * vol;'

echo "MUTATIONS $count"
[ "$count" = 22 ] || fail=1
exit "$fail"
