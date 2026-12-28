#!/usr/bin/env bash
# Mutations of the bindings' water film entrance (src/binding_api.rs add_water_film,
# pour_water and the two reads; src/water_film.rs read_state; src/wasm.rs), each against the
# test it must turn red. The lib ones go through scripts/mutant_probe.py (exact test name,
# base run first); the js ones rebuild the package and run tests/js, and are killed only when
# the named test is reported `not ok` after a clean run of the same tests. One line each:
#
#   MUT|<name>|<test>|exit=<code>|<KILLED|SURVIVED|...>|<detail>
#
# Exits 0 only when every mutation is KILLED and at least one ran. Run from the repository
# root on a clean tree (js needs node and the wasm-bindgen CLI):
#
#   bash scripts/water_film_entry_mutants.sh [lib|js]
#
# Author: Moroya Sakamoto
set -u
cd "$(dirname "$0")/.." || exit 9
only=${1:-all}
B=src/binding_api.rs
W=src/wasm.rs
F=src/water_film.rs
if [ -n "$(git status --porcelain -- "$B" "$W" "$F" tests/js)" ]; then
    echo "refusing: a file this script mutates or runs has uncommitted changes" >&2
    exit 9
fi
logs=$(mktemp -d)
fail=0
ran=0
verdict() {
    case "$1" in
        0) echo KILLED ;; 2) echo SURVIVED ;; 3) echo UNVIABLE ;; 4) echo NOTHING ;;
        5) echo BAD_MUTATION ;; 6) echo BASE_FAILED ;; 7) echo NOT_RESTORED ;; 8) echo KILLED_BY_OTHER_PANIC ;; 9) echo TIMEOUT ;; *) echo "EXIT_$1" ;;
    esac
}
report() { # name test code detail
    echo "MUT|$1|$2|exit=$3|$(verdict "$3")|$4"
    ran=$((ran + 1))
    [ "$3" = 0 ] || fail=1
}
lib() { # name file test from to
    [ "$only" = js ] && return
    case " $ONLY " in *" $1 "*) ;; *) return ;; esac
    python3 scripts/mutant_probe.py --file "$2" --from "$4" --to "$5" --base \
        -- --locked --profile ci-test --lib "binding_api::tests::$3" -- --exact > "$logs/$1.log" 2>&1
    report "$1" "$3" $? "$(tail -1 "$logs/$1.log")"
}
js_base=
js() { # name file test-name from to
    [ "$only" = lib ] && return
    case " $ONLY " in *" $1 "*) ;; *) return ;; esac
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
    if grep -qF -- "not ok" "$logs/$1.log" && grep "^not ok" "$logs/$1.log" | grep -qF -- "- $3"; then rc=0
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
CEIL=a_films_local_substeps_have_a_ceiling

# the film's arguments
lib A1_height_bound_gone "$B" $ARGS '        .map(|h| level(*h))' '        .map(|h| within(*h, 2e9))'
lib A2_origin_x_bound_gone "$B" $ARGS '(level(a.origin_x)?, level' '(within(a.origin_x, 2e9)?, level'
lib A3_origin_z_bound_gone "$B" $ARGS 'level(a.origin_z)?)' 'within(a.origin_z, 2e9)?)'
lib A4_negative_rate_taken "$F" $ARGS '            || config.rain.is_negative()
' ''
lib A7_length_not_compared "$F" $ARGS 'nx.checked_mul(nz) != Some(heights_m.len())' 'nx.checked_mul(nz).is_none()'
lib A5_rate_bound_gone "$B" $ARGS 'within(mm_per_hour, FILM_MAX_RATE)' 'within(mm_per_hour, 2e9)'
lib A6_rate_lost_to_zero_taken "$B" $ARGS '(mm_per_hour <= 0.0 || !rate.is_zero()).then_some(rate)' 'Some(rate)'
lib A8_heights_exchanged "$B" $INTO '        a.nx,
        a.nz,' '        a.nz,
        a.nx,'
lib A9_registered_untyped "$B" $INTO 'w.add_participant_typed(film).ok()' 'w.add_participant(Box::new(film)).ok()'
lib A10_rates_exchanged "$B" $RAIN '        rain: film_rate(a.rain_mm_per_hour)?,
        evaporation: film_rate(a.evaporation_mm_per_hour)?,' '        rain: film_rate(a.evaporation_mm_per_hour)?,
        evaporation: film_rate(a.rain_mm_per_hour)?,'
lib A11_metres_per_hour "$B" $RAIN 'within(mm_per_hour, FILM_MAX_RATE)' 'within(mm_per_hour * 1000.0, FILM_MAX_RATE)'
lib A12_edge_inverted "$B" $EDGE 'if a.open_edge {' 'if !a.open_edge {'
# gravity
lib G1_standard_gravity "$B" $EDGE 'gravity: -g.y,' 'gravity: Fix128::from_ratio(980_665, 100_000),'
lib G2_sideways_taken "$B" $ENDS 'if !g.x.is_zero() || !g.z.is_zero() || ' 'if '
lib G3_longest_step_doubled "$B" $ENDS '(1, 60);' '(1, 30);'
lib G4_lower_end_moved "$B" $ENDS '(1, 65_536);' '(1, 256);'
# the cap
lib C1_cap_on_cells_only "$B" $WORK 'if work > FILM_MAX_WORK' 'if work.min(n) > FILM_MAX_WORK'
lib C2_cap_off_by_one "$B" $WORK 'if work > FILM_MAX_WORK' 'if work >= FILM_MAX_WORK'
lib C3_worlds_substeps_left_out "$B" $WORK 'nx.checked_mul(nz)?.checked_mul(world)?' 'nx.checked_mul(nz)?'
lib C4_films_substeps_left_out "$B" $WORK '.checked_mul(world)?.checked_mul(own)' '.checked_mul(world)?.checked_mul(own.min(1))'
lib C5_other_films_not_counted "$B" $SHARE 'work = work.checked_add(film.ok()??)?;' 'work = work.max(film.ok()??);'
lib C6_substeps_not_the_worlds "$B" $SHARE 'let substeps = w.config.substeps;' 'let substeps = 8;'
# the world's substeps with films in it
lib T1_substeps_not_checked "$B" $STEPS 'Some(work) if work <= FILM_MAX_WORK => {' 'Some(_) => {'
lib T2_cap_met_refused "$B" $STEPS 'Some(work) if work <= FILM_MAX_WORK => {' 'Some(work) if work < FILM_MAX_WORK => {'
lib T3_checked_at_the_old_number "$B" $STEPS 'match films_work(w, substeps) {' 'match films_work(w, w.config.substeps) {'
lib T4_number_not_set "$B" $STEPS '            w.config.substeps = substeps;
            true' '            true'
lib T5_set_before_the_refusal "$B" $STEPS '        _ => false,
    }
}

/// [`film_work`] summed' '        _ => {
            w.config.substeps = substeps;
            false
        }
    }
}

/// [`film_work`] summed'
# the ceiling of the local substeps
lib L1_the_laws_own_ceiling "$B" $CEIL 'const FILM_MAX_LOCAL_SUBSTEPS: u32 = 256;' 'const FILM_MAX_LOCAL_SUBSTEPS: u32 = 4096;'
lib L2_ceiling_one_more "$B" $CEIL 'const FILM_MAX_LOCAL_SUBSTEPS: u32 = 256;' 'const FILM_MAX_LOCAL_SUBSTEPS: u32 = 257;'
lib L3_ceiling_not_given "$B" $CEIL '        max_local_substeps: FILM_MAX_LOCAL_SUBSTEPS,
' ''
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

# what only the package shows: the order of the arguments and the saved state
IDX="a pour goes into the cell under its point and into the film it names"
BOTH="rain less evaporation is what stands, and the ledger names each part"
OPEN="an open cell drains at the critical rate in either step size"
SUBS="setSubsteps keeps to the films' cap and a world without a film takes any number"
SNAP="a water film rewinds to the same bits, in its own world and in a fresh one"
if [ "$only" != lib ]; then
    for t in "$IDX" "$BOTH" "$OPEN" "$SUBS" "$SNAP"; do
        grep -qF "\"$t\"" tests/js/bindings.test.mjs \
            || { echo "error: no test in tests/js/bindings.test.mjs is named: $t" >&2; exit 9; }
    done
fi
js W1_origins_exchanged "$W" "$IDX" '            origin_x,
            origin_z,
            heights,' '            origin_x: origin_z,
            origin_z: origin_x,
            heights,'
js W2_pour_point_exchanged "$W" "$IDX" 'index as usize, x, z, volume)' 'index as usize, z, x, volume)'
js W3_rain_and_evaporation_exchanged "$W" "$BOTH" '            rain_mm_per_hour,
            evaporation_mm_per_hour,
            open_edge,' '            rain_mm_per_hour: evaporation_mm_per_hour,
            evaporation_mm_per_hour: rain_mm_per_hour,
            open_edge,'
js W4_grid_sides_exchanged "$W" "$IDX" '            nx: nx as usize,
            nz: nz as usize,' '            nx: nz as usize,
            nz: nx as usize,'
js W5_edge_always_closed "$W" "$OPEN" '            open_edge,' '            open_edge: open_edge && nx == 0,'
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
exit_code=$fail
[ "$ran" -gt 0 ] || { echo "error: no mutation ran" >&2; exit_code=1; }
echo "mutations run: $ran, logs in $logs"
exit $exit_code
