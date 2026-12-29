#!/usr/bin/env bash
# Mutations of the bindings' water film entrance (src/binding_api.rs add_water_film,
# pour_water and the two reads; src/water_film.rs read_state, the limit on deep work and the
# causes of a refusal; src/wasm.rs), each against the
# test it must turn red. The lib and int ones go through scripts/mutant_probe.py (exact test name,
# base run first); the js ones rebuild the package and run tests/js, and are killed only when
# the named test is reported `not ok` after a clean run of the same tests. One line each:
#
#   MUT|<name>|<test>|exit=<code>|<KILLED|SURVIVED|...>|<detail>
#
# Exits 0 only when every mutation named here ran and is KILLED; stops at the first one whose
# text or test is not found. Run from the repository
# root on a clean tree (js needs node and the wasm-bindgen CLI):
#
#   bash scripts/water_film_entry_mutants.sh [lib|int|spray|js]
#
# `spray` is the entrance of the spray off the films (add_water_spray), in the lib tests.
#
# Author: Moroya Sakamoto
set -u
cd "$(dirname "$0")/.." || exit 9
only=${1:-all}
B=src/binding_api.rs
W=src/wasm.rs
F=src/water_film.rs
P=src/solver/participants.rs
if [ -n "$(git status --porcelain -- "$B" "$W" "$F" "$P" tests)" ]; then
    echo "refusing: a file this script mutates or runs has uncommitted changes" >&2
    exit 9
fi
logs=$(mktemp -d)
fail=0
ran=0
verdict() { # code detail; a wrong call of the probe ends with 2 as well
    case "$1" in
        0) echo KILLED ;; 2) case "$2" in *'PROBE|survived'* | [0-9]*' red') echo SURVIVED ;; *) echo NOT_RUN ;; esac ;; 3) echo UNVIABLE ;; 4) echo NOTHING ;;
        5) echo BAD_MUTATION ;; 6) echo BASE_FAILED ;; 7) echo NOT_RESTORED ;; 8) echo KILLED_BY_OTHER_PANIC ;; 9) echo TIMEOUT ;; *) echo "EXIT_$1" ;;
    esac
}
report() { # name test code detail
    echo "MUT|$1|$2|exit=$3|$(verdict "$3" "$4")|$4"
    ran=$((ran + 1))
    [ "$3" = 0 ] || fail=1
    case "$(verdict "$3" "$4")" in
        NOT_RUN | BAD_MUTATION | NOTHING)
            echo "stopped: $1 was not planted or its test was not there" >&2
            exit 9 ;;
    esac
}
probe() { # name file test from to target...
    local name=$1 file=$2 test=$3 from=$4 to=$5
    shift 5
    python3 scripts/mutant_probe.py --file "$file" --from="$from" --to="$to" --base \
        -- --locked --profile ci-test "$@" "$test" -- --exact > "$logs/$name.log" 2>&1
    report "$name" "$test" $? "$(tail -1 "$logs/$name.log")"
}
lib() { # name file test from to
    [ "$only" = all ] || [ "$only" = lib ] || return
    probe "$1" "$2" "binding_api::tests::$3" "$4" "$5" --lib
}
spray() { # name file test from to
    [ "$only" = all ] || [ "$only" = spray ] || return
    probe "$1" "$2" "binding_api::tests::$3" "$4" "$5" --lib
}
int() { # name file test from to
    [ "$only" = all ] || [ "$only" = int ] || return
    probe "$1" "$2" "$3" "$4" "$5" --test analytic_water_film
}
js_base=
js() { # name file test-name from to
    [ "$only" = all ] || [ "$only" = js ] || return
    local rc
    if [ -z "$js_base" ]; then
        bash scripts/run_js_binding_tests.sh > "$logs/js-base.log" 2>&1 && js_base=ok || js_base=red
    fi
    if [ "$js_base" = red ]; then report "$1" "$3" 6 "the unchanged tree is red"; return; fi
    if ! grep -qF -- "- $3" "$logs/js-base.log"; then report "$1" "$3" 4 "no such test ran"; return; fi
    if ! FROM="$4" TO="$5" python3 - "$2" <<'PY'
import os, sys
p = sys.argv[1]
s = open(p, encoding="utf-8").read()
if s.count(os.environ["FROM"]) != 1:
    sys.exit(f"{s.count(os.environ['FROM'])} places")
open(p, "w", encoding="utf-8").write(s.replace(os.environ["FROM"], os.environ["TO"]))
PY
    then report "$1" "$3" 5 "the text to change is not there once"; return; fi
    bash scripts/run_js_binding_tests.sh > "$logs/$1.log" 2>&1
    git checkout -q -- "$2"
    if [ "$(grep "^not ok" "$logs/$1.log" | grep -cF -- "- $3")" -gt 0 ]; then rc=0
    elif grep -q "^# tests" "$logs/$1.log"; then rc=2
    else rc=3; fi
    report "$1" "$3" $rc "$(grep -c '^not ok' "$logs/$1.log") red"
}

ARGS=a_water_films_arguments_are_checked
POUR=a_pours_arguments_are_checked
INTO=a_pour_goes_into_the_cell_under_its_point
RAIN=a_water_film_takes_its_rain_and_its_evaporation
EDGE=a_water_film_drains_over_its_open_edge_under_the_worlds_gravity
ENDS=a_water_films_gravity_has_two_ends
WORK=the_water_films_cap_is_on_the_work_of_a_step
SHARE=the_films_of_a_world_share_the_cap
STEPS=the_worlds_substeps_stay_inside_the_films_cap
CEIL=a_films_ceiling_selects_the_stages
PASSES=a_film_deeper_than_its_passes_stops_and_says_so
LIMIT=a_films_work_on_deep_water_has_a_limit
BUDGET=films_and_attractions_share_one_budget

# the film's arguments
lib A1_height_bound_gone "$B" $ARGS '        .map(|h| level(*h))' '        .map(|h| within(*h, 2e9))'
lib A2_origin_x_bound_gone "$B" $ARGS '(level(a.origin_x)?, level' '(within(a.origin_x, 2e9)?, level'
lib A3_origin_z_bound_gone "$B" $ARGS 'level(a.origin_z)?)' 'within(a.origin_z, 2e9)?)'
lib A4_negative_rate_taken "$F" $ARGS '            || config.rain.is_negative()
' ''
lib A7_length_not_compared "$F" $ARGS 'nx.checked_mul(nz) != Some(heights_m.len())' 'nx.checked_mul(nz).is_none()'
lib A5_rate_bound_gone "$B" $ARGS 'within(mm_per_hour, FILM_MAX_RATE)' 'within(mm_per_hour, 2e9)'
lib A6_rate_lost_to_zero_taken "$B" $ARGS '(mm_per_hour == 0.0 || !rate.is_zero()).then_some(rate)' 'Some(rate)'
lib A8_heights_exchanged "$B" $INTO '        a.nx,
        a.nz,' '        a.nz,
        a.nx,'
lib A9_registered_untyped "$B" $INTO 'return w.add_participant_typed(film).ok();' 'return w.add_participant(Box::new(film)).ok();'
lib A10_rates_exchanged "$B" $RAIN '        rain: film_rate(a.rain_mm_per_hour)?,
        evaporation: film_rate(a.evaporation_mm_per_hour)?,' '        rain: film_rate(a.evaporation_mm_per_hour)?,
        evaporation: film_rate(a.rain_mm_per_hour)?,'
lib A11_metres_per_hour "$B" $RAIN 'within(mm_per_hour, FILM_MAX_RATE)' 'within(mm_per_hour * 1000.0, FILM_MAX_RATE)'
lib A12_edge_inverted "$B" $EDGE 'if a.open_edge {' 'if !a.open_edge {'
# gravity
lib G1_standard_gravity "$B" $EDGE '        gravity,
        rain' '        gravity: Fix128::from_ratio(980_665, 100_000),
        rain'
lib G2_sideways_taken "$B" $ENDS '(g.x.is_zero() && g.z.is_zero() && g.y' '(g.y'
lib G3_longest_step_doubled "$B" $ENDS 'FILM_LONGEST_STEP: (i64, i64) = (1, 60);' 'FILM_LONGEST_STEP: (i64, i64) = (1, 30);'
lib G4_lower_end_moved "$B" $ENDS '(1, 65_536);' '(1, 256);'
# the cap
lib C1_cap_on_cells_only "$B" $WORK 'if work > RESIDENT_MAX_WORK {
        return None;
    }
    if !a.spray' 'if work.min(n) > RESIDENT_MAX_WORK {
        return None;
    }
    if !a.spray'
lib C2_cap_off_by_one "$B" $WORK 'if work > RESIDENT_MAX_WORK {
        return None;
    }
    if !a.spray' 'if work >= RESIDENT_MAX_WORK {
        return None;
    }
    if !a.spray'
lib C3_worlds_substeps_left_out "$B" $WORK 'nx.checked_mul(nz)?.checked_mul(world)?' 'nx.checked_mul(nz)?'
lib C4_films_substeps_left_out "$B" $WORK '.checked_mul(world)?.checked_mul(own)' '.checked_mul(world)?.checked_mul(own.min(1))'
lib C5_other_films_not_counted "$B" $SHARE 'work = work.checked_add(film.ok()??)?;' 'work = work.max(film.ok()??);'
lib C6_substeps_not_the_worlds "$B" $SHARE 'let substeps = w.config.substeps;
    let work = film_work(' 'let substeps = 8;
    let work = film_work('
# the world's substeps with films in it
lib T1_substeps_not_checked "$B" $STEPS 'Some(work) if work <= RESIDENT_MAX_WORK => {' 'Some(_) => {'
lib T2_cap_met_refused "$B" $STEPS 'Some(work) if work <= RESIDENT_MAX_WORK => {' 'Some(work) if work < RESIDENT_MAX_WORK => {'
lib T3_checked_at_the_old_number "$B" $STEPS 'match residents_work(w, substeps) {' 'match residents_work(w, w.config.substeps) {'
lib T4_number_not_set "$B" $STEPS '            w.config.substeps = substeps;
            true' '            true'
lib T5_set_before_the_refusal "$B" $STEPS '        _ => false,
    }
}

/// The work of the world' '        _ => {
            w.config.substeps = substeps;
            false
        }
    }
}

/// The work of the world'
# the ceiling of the local substeps
lib L1_the_laws_own_ceiling "$B" $CEIL 'const FILM_MAX_LOCAL_SUBSTEPS: u32 = 256;' 'const FILM_MAX_LOCAL_SUBSTEPS: u32 = 4096;'
lib L2_ceiling_one_more "$B" $CEIL 'const FILM_MAX_LOCAL_SUBSTEPS: u32 = 256;' 'const FILM_MAX_LOCAL_SUBSTEPS: u32 = 257;'
lib L3_ceiling_not_given "$B" $CEIL '        max_local_substeps: FILM_MAX_LOCAL_SUBSTEPS,
' ''
lib L4_three_quarters_of_the_passes "$B" $PASSES 'const FILM_MAX_LOCAL_SUBSTEPS: u32 = 256;' 'const FILM_MAX_LOCAL_SUBSTEPS: u32 = 192;'
lib L5_twice_the_passes "$B" $PASSES 'const FILM_MAX_LOCAL_SUBSTEPS: u32 = 256;' 'const FILM_MAX_LOCAL_SUBSTEPS: u32 = 512;'
lib L6_one_part_more "$B" $PASSES 'const FILM_MAX_LOCAL_SUBSTEPS: u32 = 256;' 'const FILM_MAX_LOCAL_SUBSTEPS: u32 = 264;'
# the limit on the work on deep water
lib D1_limit_not_given "$B" $LIMIT '
        .with_work_limit(FILM_MAX_DEEP_WORK);' ';'
lib D2_twice_the_limit "$B" $LIMIT '.with_work_limit(FILM_MAX_DEEP_WORK);' '.with_work_limit(2 * FILM_MAX_DEEP_WORK);'
lib D3_half_the_limit "$B" $LIMIT '.with_work_limit(FILM_MAX_DEEP_WORK);' '.with_work_limit(FILM_MAX_DEEP_WORK / 2);'
lib D15_limit_one_more "$B" $LIMIT '.with_work_limit(FILM_MAX_DEEP_WORK);' '.with_work_limit(FILM_MAX_DEEP_WORK + 1);'
AT=the_work_on_deep_faces_has_a_limit
STEP=the_limit_on_deep_work_is_per_step_of_the_world
int D4_limit_met_refused "$F" $AT '(work > self.work_limit)' '(work >= self.work_limit)'
int D5_stages_not_checked "$F" $AT 'if let Some(over) = self.over_work(work_of(u64::from(least), local.len(), ncell)) {' 'if let Some(over) = self.over_work(0) {'
int D6_local_substeps_not_checked "$F" $AT '            self.over_work(work_of(
                u64::try_from(need).unwrap_or(u64::MAX),
                local.len(),
                ncell,
            ))' '            None'
int D7_each_substep_on_its_own "$F" $STEP '_ => self.step_work.saturating_add(self.deep_work.work),' '_ => self.deep_work.work,'
int D8_never_starts_again "$F" $STEP '        if ctx.substep_index() == 0 {' '        if ctx.substep_index() == usize::MAX {'
int D9_faces_not_counted "$F" $AT '.saturating_mul(of(faces))' '.saturating_mul(of(faces.min(1)))'
int D10_cells_of_a_pass_not_counted "$F" $AT '.saturating_add(of(cells));' '.saturating_add(0 * of(cells));'
int D11_a_face_counts_nineteen "$F" $AT 'WORK_PER_FACE: u64 = 20;' 'WORK_PER_FACE: u64 = 19;'
int D12_a_cell_counts_nine "$F" $AT 'WORK_PER_CELL: u64 = 10;' 'WORK_PER_CELL: u64 = 9;'
BACK=a_step_a_film_refuses_is_taken_back
lib D13_step_not_taken_back "$B" $BACK 'w.restore_world(&before?).ok();' 'before.as_ref().map(|_| ());'
lib D14_work_reached_not_kept "$F" $BACK 'Some(FilmRefusalCause::Work(reached)) => reached,' 'Some(FilmRefusalCause::Work(_)) => self.step_work,'
# one budget for films and attractions
lib B1_films_not_counted "$B" $BUDGET '} else if kind == WATER_FILM_PARTICIPANT_KIND {' '} else if kind == WATER_FILM_PARTICIPANT_KIND && substeps == 0 {'
lib B2_attractions_not_counted "$B" $BUDGET 'if kind == NBODY_PARTICIPANT_KIND {
            let bodies' 'if kind == NBODY_PARTICIPANT_KIND && substeps == 0 {
            let bodies'
# why a film stopped the world
DEEP=a_film_too_deep_to_step_says_so
lib R1_causes_exchanged "$F" $DEEP 'self.refusal(FilmRefusalCause::TooDeep, Some(c), None)' 'self.refusal(FilmRefusalCause::Stages, Some(c), None)'
int R5_wave_named_as_stages "$F" a_wave_past_eight_cells_a_substep_is_refused 'Some(FilmRefusalCause::FastWave)' 'Some(FilmRefusalCause::Stages)'
int R6_passes_named_as_stages "$F" the_ceiling_selects_the_method '*cause = FilmRefusalCause::Passes(u64::from(least));' '*cause = FilmRefusalCause::Stages;'
int R7_work_named_as_stages "$F" $AT 'then_some(FilmRefusalCause::Work(work))' 'then_some(FilmRefusalCause::Stages)'
lib R2_no_report "$B" $DEEP 'w.participant_as::<WaterFilm, _>(*index, WaterFilm::last_refusal)?' 'w.participant_as::<WaterFilm, _>(*index, |_| None)?'
FORGOTTEN=a_films_refusal_is_forgotten_by_the_next_step
lib R3_report_kept_after_a_step "$F" $FORGOTTEN '        self.last_refusal = None;
        if h <= Fix128::ZERO {' '        if h <= Fix128::ZERO {'
lib R4_report_kept_after_a_restore "$F" $FORGOTTEN '        self.last_refusal = None;
        let mut at = HEADER_LEN;' '        let mut at = HEADER_LEN;'
# the pour
lib P1_depth_limit_gone "$B" $POUR ' || f.depths()[i + k * nx] + quanta > deepest' ''
lib P2_volume_limit_gone "$B" $POUR 'if volume > area * quanta_to_metres(deepest)' 'if volume < Fix128::ZERO'
lib P3_returns_what_was_asked "$B" $INTO 'Some((quanta_to_metres(f.deposit(x, z, volume)) * area).to_f64())' '{
            f.deposit(x, z, volume);
            Some(volume.to_f64())
        }'
lib P4_under_a_quantum_taken "$B" $POUR 'if quanta <= 0 || ' 'if '
# the reads
lib read_depth_eight_bytes_on "$F" $INTO '                .map(|c| i64_at(c, 0))
                .collect(),' '                .map(|c| i64_at(c, 8))
                .collect(),'
lib read_totals_exchanged "$B" $RAIN '[l.rain, l.deposits, l.evaporated, l.outflow]' '[l.rain, l.deposits, l.outflow, l.evaporated]'
lib read_other_participants "$B" $POUR '!= WATER_FILM_PARTICIPANT_KIND' '== crate::world_participant::ParticipantKind::new(0)'

# the spray off the films
CARRY=a_spray_carries_the_water_from_film_to_film
ASKED=a_sprays_arguments_are_checked
WHOLE=a_film_refused_after_its_fields_were_chosen_leaves_none_behind
SHARED=a_sprays_work_is_in_the_worlds_budget
GOLD=a_mixed_water_spray_ends_on_the_pinned_digest
spray Y1_standard_gravity "$B" $ASKED '(f.config().gravity == gravity).then(' '(f.config().gravity == f.config().gravity).then('
spray Y2_drag_kept_at_zero "$B" $CARRY '    if !drag {
        config.drag_coefficient' '    if drag {
        config.drag_coefficient'
spray Y3_a_repeat_taken "$B" $ASKED ' || list.iter().enumerate().any(repeated)' ''
spray Y4_a_taken_source_taken_again "$B" $ASKED 'any(|(ports, ..)| taken(*ports))' 'any(|(ports, ..)| taken(*ports) && targets.is_empty())'
spray Y5_diameters_not_checked "$B" $ASKED 'if drag && !SPRAY_DIAMETERS' 'if !drag && !SPRAY_DIAMETERS'
spray Y6_floor_under_the_box "$B" $ASKED ' || floor < min[1] - (max[1] - min[1])' ''
spray Y7_floor_over_the_box "$B" $ASKED 'floor > max[1] || ' ''
spray Y8_fields_left_behind "$P" $WHOLE '            self.fields = board;
' ''
spray Y9_plan_not_put_back "$P" $WHOLE '.then(|| ParticipantPlan::for_stored(list, &board).ok())' '.then(|| None)'
spray Y10_work_not_counted "$B" $SHARED 'spray_work(&spray, substeps)?.checked_add(' '0_usize.checked_add('
spray Y11_others_not_counted "$B" $SHARED 'checked_add(residents_work(w, substeps)?)?;
    if work > RESIDENT_MAX_WORK {
        return None;
    }
    w.add_participant_typed(spray)' 'checked_add(0)?;
    if work > RESIDENT_MAX_WORK {
        return None;
    }
    w.add_participant_typed(spray)'
spray Y12_weight_four "$B" $SHARED 'SPRAY_PARCEL_WORK: usize = 5;' 'SPRAY_PARCEL_WORK: usize = 4;'
spray Y13_not_in_the_worlds_work "$B" $SHARED '} else if kind == WATER_SPRAY_PARTICIPANT_KIND {' '} else if kind == WATER_SPRAY_PARTICIPANT_KIND && substeps == 0 {'
spray Y14_position_and_speed_exchanged "$B" $CARRY '[x, y, z, vx, vy, vz, quanta' '[vx, vy, vz, x, y, z, quanta'
spray Y15_floor_and_escaped_exchanged "$B" $CARRY '            l.landed,
            l.floor,' '            l.floor,
            l.landed,'
spray Y16_waiting_left_out "$B" $CARRY 's.gathered(),' '0,'
spray Y17_targets_as_sources "$B" $GOLD 'let targets = a.targets.iter()' 'let targets = a.sources.iter()'
spray Y18_ids_shared "$B" films_that_spill_side_by_side_share_no_field '        .checked_mul(3)?' '        .checked_mul(2)?'

# what only the package shows: the order of the arguments and the saved state
IDX="a pour goes into the cell under its point and into the film it names"
BOTH="rain less evaporation is what stands, and the ledger names each part"
OPEN="an open cell drains at the critical rate in either step size"
SUBS="setSubsteps keeps to the films' cap and a world without a film takes any number"
SNAP="a water film rewinds to the same bits, in its own world and in a fresh one"
if [ "$only" = all ] || [ "$only" = js ]; then
    for t in "$IDX" "$BOTH" "$OPEN" "$SUBS" "$SNAP"; do
        grep -qF "\"$t\"" tests/js/bindings.test.mjs \
            || { echo "error: no test in tests/js/bindings.test.mjs is named: $t" >&2; exit 9; }
    done
fi
js W1_origins_exchanged "$W" "$IDX" '            nz: nz as usize,
            cell,
            origin_x,
            origin_z,
            heights,' '            nz: nz as usize,
            cell,
            origin_x: origin_z,
            origin_z: origin_x,
            heights,'
js W2_pour_point_exchanged "$W" "$IDX" 'index as usize, x, z, volume)' 'index as usize, z, x, volume)'
js W3_rain_and_evaporation_exchanged "$W" "$BOTH" '            rain_mm_per_hour,
            evaporation_mm_per_hour,
            open_edge,
            spray:' '            rain_mm_per_hour: evaporation_mm_per_hour,
            evaporation_mm_per_hour: rain_mm_per_hour,
            open_edge,
            spray:'
js W4_grid_sides_exchanged "$W" "$IDX" '            nx: nx as usize,
            nz: nz as usize,' '            nx: nz as usize,
            nz: nx as usize,'
js W5_edge_always_closed "$W" "$OPEN" '            open_edge,
            spray:' '            open_edge: open_edge && nx == 0,
            spray:'
js W6_substeps_set_unchecked "$W" "$SUBS" '        if binding_api::set_substeps(&mut self.inner, substeps as usize) {' '        self.inner.config.substeps = substeps as usize;
        if substeps > 0 {'
js W7_refusal_not_thrown "$W" "$SUBS" '        if binding_api::set_substeps(&mut self.inner, substeps as usize) {' '        if binding_api::set_substeps(&mut self.inner, substeps as usize) || substeps > 0 {'
# one saved field at a time is not read back
js S1_steps "$F" "$SNAP" '        self.steps = u64_at(bytes, 20);
        self.rain_carry' '        self.rain_carry'
js S2_rain_carry "$F" "$SNAP" '        self.rain_carry = fix_at(bytes, 28);
' ''
js S3_evap_carry "$F" "$SNAP" '        self.evap_carry = fix_at(bytes, 44);
' ''
js S4_ledger "$F" "$SNAP" '        self.ledger = ledger_at(bytes);
' ''
js S5_depth "$F" "$SNAP" '            self.depth[c] = i64_at(bytes, at);
' ''
js S6_dry_age "$F" "$SNAP" '            self.dry_age[c] = u32_at(bytes, at + 8);
' ''
js S7_fed "$F" "$SNAP" '            self.fed[c] = i64_at(bytes, at + 12);
' ''
case "$only" in all) parts='lib|int|js' ;; *) parts=$only ;; esac
named=$(grep -cE "^($parts) [A-Za-z]+[0-9_]" "scripts/$(basename "$0")")
[ "$named" -gt 0 ] || { echo "error: no mutation is named" >&2; fail=1; }
[ "$ran" = "$named" ] || { echo "error: $ran of $named mutations ran" >&2; fail=1; }
echo "mutations run: $ran of $named, logs in $logs"
exit $fail
