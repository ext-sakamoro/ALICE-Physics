#!/usr/bin/env bash
# Mutations of the water spray's release interval (src/water_spray.rs substep, check_state,
# parcel_bound), each against the test it must turn red, through scripts/mutant_probe.py
# (exact test name, base run first). One line each:
#
#   MUT|<name>|<test>|exit=<code>|<KILLED|SURVIVED|...>|<detail>
#
# Exits 0 only when every mutation is KILLED and at least one ran. Run from the repository
# root on a clean tree:
#
#   bash scripts/water_spray_step_mutants.sh
#
# Author: Moroya Sakamoto
set -u
cd "$(dirname "$0")/.." || exit 9
F=src/water_spray.rs
if [ -n "$(git status --porcelain -- "$F" tests/analytic_water_spray.rs)" ]; then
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
probe() { # name test from to target...
    local name=$1 test=$2 from=$3 to=$4
    shift 4
    python3 scripts/mutant_probe.py --file "$F" --from "$from" --to "$to" --base \
        -- --locked --profile ci-test "$@" "$test" -- --exact > "$logs/$name.log" 2>&1
    local rc=$?
    echo "MUT|$name|$test|exit=$rc|$(verdict "$rc")|$(tail -1 "$logs/$name.log")"
    ran=$((ran + 1))
    [ "$rc" = 0 ] || fail=1
}
mut() { probe "$@" --test analytic_water_spray; }

COUNT=the_number_of_parcels_does_not_follow_the_substep
FOURTH=a_face_starts_a_parcel_every_fourth_quarter_interval
APART=neighbouring_faces_start_apart
THROW=a_steady_nappe_flies_the_closed_form_at_two_substeps
DRY=a_dried_edge_sends_its_last_water
WATER=water_is_exact_at_every_substep_length
REWIND=a_rewind_inside_an_interval_is_bit_identical
STATE=a_tampered_payload_is_refused
BOUND=the_bound_has_the_counted_values
TALL=a_box_too_tall_for_the_bound_is_refused

# the clock and the gathered water
mut I1_interval_doubled "$COUNT" 'Fix128::from_ratio(1, 120)' 'Fix128::from_ratio(1, 60)'
mut I2_a_parcel_every_substep "$COUNT" 'if clock < due {' 'if clock < Fix128::ZERO {'
mut I3_no_margin "$FOURTH" 't - t / Fix128::from_int(1024)' 't'
mut I4_faces_start_together "$APART" 'const RELEASE_STRIDE: usize = 5;' 'const RELEASE_STRIDE: usize = 0;'
mut I5_discharge_over_the_substep "$THROW" '.emit_parcel(&s.grid, edge, bed, e, clock)' '.emit_parcel(&s.grid, edge, bed, e, h)'
mut I6_gathered_water_kept_after_a_start "$WATER" '                    clock: Fix128::ZERO,
                    gathered: 0,
                };
                if e' '                    clock: Fix128::ZERO,
                    gathered: e,
                };
                if e'
mut I7_clock_kept_after_a_start "$COUNT" '                *r = Release {
                    clock: Fix128::ZERO,' '                *r = Release {
                    clock: due - Fix128::from_raw(0, 1),'
mut I8_start_only_while_the_edge_flows "$DRY" 'if clock < due {' 'if clock < due || v.is_zero() {'
# an empty face has no brink, so letting it start is refused and the world stops
mut I9_an_empty_face_starts "$WATER" '                if e == 0 {
                    continue;
                }' ''
# the state
mut S1_clock_not_saved "$REWIND" 'out.extend_from_slice(&r.clock.lo.to_le_bytes());' 'out.extend_from_slice(&0u64.to_le_bytes());'
mut S2_gathered_water_not_saved "$REWIND" 'out.extend_from_slice(&r.gathered.to_le_bytes());' 'out.extend_from_slice(&0i64.to_le_bytes());'
mut S3_clock_at_the_interval_taken "$STATE" 'r.clock >= due ||' 'r.clock > due ||'
mut S4_negative_clock_taken "$STATE" 'r.clock.is_negative() ||' ''
mut S5_negative_water_taken "$STATE" '|| r.gathered < 0' ''
mut S6_no_limit_on_the_water_of_a_payload "$STATE" '|| taken_in > i128::from(i64::MAX)' ''
mut S7_another_version_taken "$STATE" 'if u32_at(bytes, 0) != STATE_VERSION || u64_at' 'if u64_at'
mut S8_the_water_of_a_payload_wraps "$STATE" 'let all = down.iter().map(|v| i128::from(*v)).sum::<i128>() + sum;' \
    'let all = i128::from(down.iter().fold(sum as i64, |a, v| a.wrapping_add(*v)));'
FULL=water_past_64_bits_stops_the_step
mut W1_no_limit_on_the_water_taken_in "$FULL" '                taken_in = taken_in
                    .checked_add(e)
                    .ok_or(ParticipantFault::OutOfRange)?;
' ''
mut W2_no_limit_on_a_launch "$FULL" 'parcel.quanta <= 0 || !fits' 'parcel.quanta <= 0'
probe H1_substep_below_zero_taken water_spray::tests::a_substep_below_zero_is_out_of_range \
    'if h.is_negative() {' 'if h.is_negative() && h.is_zero() {' --lib
# the bound
mut B1_without_the_two_more "$BOUND" '            + 2;' '            + 0;'
mut B2_no_limit_on_the_steps "$TALL" 'if n == MAX_FLIGHT_STEPS {' 'if n == 2 * MAX_FLIGHT_STEPS {'
probe B3_braking_at_the_starting_speed water_spray::tests::the_slow_fall_step_stays_below_the_closed_form \
    'let top = w.checked_add(g.checked_mul(d)?)?.checked_add(ulp)?;' 'let top = w.checked_add(ulp)?;' --lib
[ "$ran" -gt 0 ] || { echo "error: no mutation ran" >&2; fail=1; }
echo "mutations run: $ran, logs in $logs"
exit $fail
