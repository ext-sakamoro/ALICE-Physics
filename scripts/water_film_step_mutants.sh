#!/usr/bin/env bash
# Mutations of the water film's flow over a step in the bed and onto dry ground
# (src/water_film.rs weir_flow, over_crest, step_once) and of the stages the deep faces take
# (stage_count, stage_need, stage_deep_faces), each against the oracle of
# tests/analytic_water_film.rs it must turn red, through scripts/mutant_probe.py (exact test
# name, base run first). One line each:
#
#   MUT|<name>|<test>|exit=<code>|<KILLED|SURVIVED|...>|<detail>
#
# Exits 0 only when every mutation is KILLED and at least one ran. Run from the repository
# root on a clean tree:
#
#   bash scripts/water_film_step_mutants.sh
#
# Author: Moroya Sakamoto
set -u
cd "$(dirname "$0")/.." || exit 9
F=src/water_film.rs
if [ -n "$(git status --porcelain -- "$F" tests/analytic_water_film.rs)" ]; then
    echo "refusing: a file this script mutates or runs has uncommitted changes" >&2
    exit 9
fi
logs=$(mktemp -d)
fail=0
ran=0
verdict() {
    case "$1" in
        0) echo KILLED ;; 2) echo SURVIVED ;; 3) echo UNVIABLE ;; 4) echo NOTHING ;;
        5) echo BAD_MUTATION ;; 6) echo BASE_FAILED ;; 7) echo NOT_RESTORED ;; 9) echo TIMEOUT ;; *) echo "EXIT_$1" ;;
    esac
}
mut() { # name test from to
    probe "$1" "$2" "$3" "$4" --test analytic_water_film
}
unit() { # name test from to
    probe "$1" "water_film::tests::$2" "$3" "$4" --lib
}
probe() { # name test from to target...
    local name=$1 test=$2 from=$3 to=$4
    shift 4
    set -- "$@" "$test"
    python3 scripts/mutant_probe.py --file "$F" --from "$from" --to "$to" --base \
        -- --locked --profile ci-test "$@" -- --exact > "$logs/$name.log" 2>&1
    local rc=$?
    echo "MUT|$name|$test|exit=$rc|$(verdict "$rc")|$(tail -1 "$logs/$name.log")"
    ran=$((ran + 1))
    [ "$rc" = 0 ] || fail=1
}

FACE=a_step_in_the_bed_takes_the_free_and_the_submerged_weir
TIME=two_basins_level_over_a_submerged_step_in_the_closed_form_time
SILL=a_drowned_sill_finds_its_level
STAIR=a_slope_steeper_than_the_film_per_cell_is_a_stair_of_weirs
POUR=a_pour_runs_over_dry_ground
DEPTH=a_pour_stands_at_the_critical_depth_of_its_cell
DAM=a_dam_break_passes_no_more_than_the_critical_flux

# the flux over a step
SUB='critical(2 * below * below * drive, k.critical)'
mut F1_coefficient_nine_tenths "$FACE" "$SUB" "$SUB * 9 / 10"
mut F2_change_at_a_half "$FACE" 'if 3 * below > 2 * h {' 'if 2 * below > h {'
mut F3_no_submerged_weir "$FACE" 'if 3 * below > 2 * h {' 'if 3 * below > 3 * h {'
mut F4_no_lubrication_limit "$FACE" '    lesser_transfer(h3.checked_mul(drive), k.lubrication, weir).0' '    weir'
mut F5_depth_below_from_the_upper_side "$FACE" '(over(a.max(b)), over(a.min(b)))' '(over(a.max(b)), over(a.max(b)))'
mut F6_crest_is_the_lower_bed "$FACE" 'let crest = first.0.max(second.0);' 'let crest = first.0.min(second.0);'
mut T1_coefficient_nine_tenths_in_time "$TIME" "$SUB" "$SUB * 9 / 10"
mut T2_no_submerged_weir_in_time "$TIME" 'if 3 * below > 2 * h {' 'if 3 * below > 3 * h {'
# which faces are steps
STEP='if a.is_none() || b.is_none() || (sa.0 - sb.0).abs() > h_film {'
mut S1_every_step_is_level_ground "$STAIR" "$STEP" 'if a.is_none() || b.is_none() {'
mut S2_level_ground_is_a_step "$STAIR" "$STEP" 'if a.is_none() || b.is_none() || (sa.0 - sb.0).abs() > 0 {'
mut S3_level_ground_is_a_weir "$DEPTH" "$STEP" 'if a.is_none() || b.is_none() || (sa.0 - sb.0).abs() >= 0 {'
mut S3_level_ground_is_a_weir_dam "$DAM" "$STEP" 'if a.is_none() || b.is_none() || (sa.0 - sb.0).abs() >= 0 {'
mut S4_step_needs_no_local_substeps "$SILL" 'need = need.max(weir_flow(h, below, k).saturating_mul(8).div_ceil(e));' ''
# dry ground
mut D1_dry_ground_refused "$POUR" '            // otherwise the film flux (lubrication, capped by critical)' '            if (sa.1 == 0) != (sb.1 == 0) {
                return Err(ParticipantFault::OutOfRange);
            }
            // otherwise the film flux (lubrication, capped by critical)'
# the stages of the deep faces
MOUND=stages_match_many_short_steps_in_two_dimensions
WAVE=a_wave_past_eight_cells_a_substep_is_refused
CEILING=the_ceiling_selects_the_method
EIGHTHS=each_eighth_counts_its_own_stages
QUANTUM=stages_carry_less_than_a_quantum
HOLES=stages_leave_the_holes_that_local_substeps_leave
ORDINARY=ordinary_scenes_stay_below_the_ceiling
GROUND=the_height_of_the_ground_does_not_matter
POOLS=two_small_pools_level_in_stages
RISE='if potential(&depth) + left > before + rounding {'
mut G1_weight_doubled "$MOUND" '+ (2 * j - 1) * 2 * m)' '+ (2 * j - 1) * 4 * m)'
mut G2_older_stage_lost "$MOUND" 'last[n] = across[n];' 'last[n] = next;'
mut G4_edge_height_left_out "$GROUND" "$RISE" 'if potential(&depth) > before + rounding {'
mut G5_every_stage_in_quanta "$QUANTUM" 'const STAGE_BITS: u32 = 16;' 'const STAGE_BITS: u32 = 0;'
mut G6_pool_keeps_its_old_volume "$POOLS" 'let v = volume[n] + (net[ncell + n] >> STAGE_BITS);' 'let v = volume[n];'
mut G13_refused_work_not_reported "$CEILING" '                self.deep_work = next.deep_work;
' ''
mut G15_water_over_the_edge_not_booked "$GROUND" '                if b.is_none() {
                    edge_out += t;
                    self.face_out[*f] += t;
                }
                moved += t.unsigned_abs();
            }
        }
        // local substeps' '                moved += t.unsigned_abs();
            }
        }
        // local substeps'
mut G16_one_part "$HOLES" 'const STAGED_PARTS: u32 = 8;' 'const STAGED_PARTS: u32 = 1;'
mut G17_wave_limit_ignored "$WAVE" 'if staged && waves_across(deepest, k) > STAGED_PARTS {' 'if staged && waves_across(deepest, k) == 0 {'
mut G18_switch_turned_round "$CEILING" 'let staged = need > limit;' 'let staged = need < limit;'
mut G19_holes_not_counted "$HOLES" 'self.deep_work.holes += 1;' ''
mut G20_deepest_left_at_nothing "$HOLES" 'self.deep_work.deepest_hole = self.deep_work.deepest_hole.max(is);' ''
# how many stages, and the ceiling on them
OVER='if spent.saturating_add(stages).saturating_add(after) > cfg.max_local_substeps {'
mut C1_no_margin "$CEILING" '(12 * u128::from(deepest).pow(3))' '(8 * u128::from(deepest).pow(3))'
mut C2_first_count_for_all "$EIGHTHS" 'self.stage_need(local, &depth, k)?' 'self.stage_need(local, &self.depth, k)?'
mut C3_first_check_with_eight_times_the_first "$EIGHTHS" '(STAGED_PARTS - 1) * MIN_STAGES' '(STAGED_PARTS - 1) * stages'
mut C4_smallest_count_nothing "$CEILING" '(STAGED_PARTS - 1) * MIN_STAGES' '(STAGED_PARTS - 1) * 0'
mut C5_later_parts_not_checked "$CEILING" "$OVER" 'if part == 0 && stages.saturating_add(after) > cfg.max_local_substeps {'
mut C6_passes_not_added_up "$CEILING" "$OVER" 'if stages.saturating_add(after) > cfg.max_local_substeps {'
mut C7_step_edge_side_turned "$GROUND" '(None, Some(b)) => -2 * i128::from(heights[*b]) * t,' '(None, Some(b)) => 2 * i128::from(heights[*b]) * t,'
mut C8_water_over_a_first_side_edge_not_booked "$GROUND" '                if a.is_none() {
                    edge_out -= t;
                    self.face_out[*f] -= t;
                }
                if b.is_none() {
                    edge_out += t;' '                if b.is_none() {
                    edge_out += t;'
unit C9_any_number_of_stages a_part_past_the_most_stages_is_refused_under_any_ceiling '            if stages > MAX_STAGES {
                return None;
            }
' ''
mut C10_quanta_left_over_a_pool_lost "$ORDINARY" 'if left <= 0 {' 'if left <= i128::MAX {'
# the fluxes without a needless division
LESSER=the_lesser_transfer_is_the_minimum
unit L1_the_bound_itself_divided_out "$LESSER" 'if v >= above =>' 'if v > above =>'
unit L2_one_not_added "$LESSER" '        .checked_add(1)
        .and_then' '        .checked_add(0)
        .and_then'
unit L3_no_end_read_as_nothing "$LESSER" '(None, _) => (other, other < u128::MAX),' '(None, _) => (0, false),'
FLOW=the_film_flow_is_the_lesser_of_both_fluxes
unit L4_least_root_too_large "$FLOW" 'let half = (127 - h3.max(1).leading_zeros()) / 2;' 'let half = (127 - h3.max(1).leading_zeros()).div_ceil(2);'
unit L5_critical_flux_never_asked "$FLOW" '.is_none_or(|bound| *v < bound)' '.is_none_or(|bound| *v < bound || bound > 0)'
F=src/math.rs mut R1_root_not_corrected the_integer_square_root_is_exact '    let root = root - u128::from(rem < u128::from(q * q));
' ''
# what the stages leave is checked: with stages far too few, in the unit tests
CELL=stages_that_empty_a_cell_below_nothing_are_refused
POOL=stages_that_empty_a_pool_below_nothing_are_refused
RAISE=stages_that_raise_the_potential_are_refused
ROUND=a_rise_is_taken_up_to_the_rounding_and_no_further
unit U1_a_cell_below_zero_accepted "$CELL" 'if depth[c] < 0 {
                    return None;' 'if depth[c] < i64::MIN + 1 {
                    return None;'
unit U2_a_pool_below_zero_accepted "$POOL" 'if volume[n] < 0 {' 'if volume[n] < i128::MIN + 1 {'
unit U3_potential_not_checked "$RAISE" "$RISE" 'if potential(&depth) + left > i128::MAX - 1 {'
unit U4_no_allowance_for_rounding "$ROUND" "$RISE" 'if potential(&depth) + left > before + rounding * 0 {'
unit U5_allowance_without_the_stages "$ROUND" '2 * s * ((eta(*a, *b) - eta(*b, *a)).abs() + 1)' '2 * ((eta(*a, *b) - eta(*b, *a)).abs() + 1)'
unit U6_allowance_twice_as_wide "$ROUND" '2 * s * ((eta(*a, *b) - eta(*b, *a)).abs() + 1)' '4 * s * ((eta(*a, *b) - eta(*b, *a)).abs() + 1)'
[ "$ran" -gt 0 ] || { echo "error: no mutation ran" >&2; fail=1; }
echo "mutations run: $ran, logs in $logs"
exit $fail
