#!/usr/bin/env bash
# Mutations of the water film's flow over a step in the bed and onto dry ground
# (src/water_film.rs weir_flow, over_crest, step_once) and of the stages the deep faces take
# (stage_count, wave_pieces, stage_deep_faces), each against the oracle of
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
    python3 scripts/mutant_probe.py --file "$F" --from "$3" --to "$4" --base \
        -- --locked --profile ci-test --test analytic_water_film "$2" -- --exact > "$logs/$1.log" 2>&1
    local rc=$?
    echo "MUT|$1|$2|exit=$rc|$(verdict "$rc")|$(tail -1 "$logs/$1.log")"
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
mut F4_no_lubrication_limit "$FACE" '    lub.min(weir)
}' '    lub.max(weir)
}'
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
mut D1_dry_ground_refused "$POUR" '            let lub = h3.checked_mul(e).map_or(u128::MAX, |v| v / k.lubrication);
            let crit_below_lub' '            if (sa.1 == 0) != (sb.1 == 0) {
                return Err(ParticipantFault::OutOfRange);
            }
            let lub = h3.checked_mul(e).map_or(u128::MAX, |v| v / k.lubrication);
            let crit_below_lub'
# the stages of the deep faces
MOUND=stages_match_many_short_steps_in_two_dimensions
WAVE=a_wave_faster_than_a_cell_a_substep_keeps_its_shape
BOARD=a_checkerboard_dies_out
WAYS=every_way_through_a_deep_substep_is_counted
ORDINARY=ordinary_scenes_stay_below_the_ceiling
GROUND=the_height_of_the_ground_does_not_matter
mut G1_weight_doubled "$MOUND" '+ (2 * j - 1) * 2 * m)' '+ (2 * j - 1) * 4 * m)'
mut G2_older_stage_lost "$MOUND" 'last[n] = across[n];' 'last[n] = next;'
mut G3_potential_not_checked "$BOARD" 'if potential(&depth) + left > before {' 'if potential(&depth) + left > i128::MAX - 1 {'
mut G4_edge_height_left_out "$GROUND" 'if potential(&depth) + left > before {' 'if potential(&depth) > before {'
mut G5_every_stage_in_quanta "$MOUND" 'const STAGE_BITS: u32 = 16;' 'const STAGE_BITS: u32 = 0;'
mut G6_pool_keeps_its_old_volume "$ORDINARY" 'let v = volume[n] + (net[ncell + n] >> STAGE_BITS);' 'let v = volume[n];'
mut G7_two_stages_too_few "$BOARD" '        s += 2;
    }
    s
}' '        s += 2;
    }
    (s - 2).max(3)
}'
mut G8_no_parts_for_waves "$WAVE" '.map_or(u32::MAX, |p| p.max(1))' '.map_or(u32::MAX, |p| p.min(1))'
mut G9_no_margin_in_the_first_try "$WAYS" 'passes(need.saturating_mul(3).div_ceil(2))' 'passes(need)'
mut G10_no_second_try "$WAYS" 'if second > first && second < need && second <= limit {' 'if second < first && second < need && second <= limit {'
mut G11_ceiling_ignored_by_stages "$WAYS" 'first < need && first <= limit;' 'first < need;'
mut G12_ceiling_ignored_by_the_second_try "$WAYS" 'if second > first && second < need && second <= limit {' 'if second > first && second < need {'
mut G13_refused_work_not_reported "$WAYS" '                self.deep_work = next.deep_work;
' ''
mut G14_a_cell_below_zero_accepted "$WAYS" 'if depth[c] < 0 {
                    return None;' 'if depth[c] < i64::MIN + 1 {
                    return None;'
mut G15_water_over_the_edge_not_booked "$ORDINARY" '                    if b.is_none() {
                        edge_out += t;
                        self.face_out[*f] += t;
                    }
                    moved += t.unsigned_abs();
                }
                done = true;' '                    moved += t.unsigned_abs();
                }
                done = true;'
[ "$ran" -gt 0 ] || { echo "error: no mutation ran" >&2; fail=1; }
echo "mutations run: $ran, logs in $logs"
exit $fail
