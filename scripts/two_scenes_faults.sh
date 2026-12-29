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
#   bash scripts/water_film_entry_mutants.sh [lib|int|js]
#
# Author: Moroya Sakamoto
set -u
cd "$(dirname "$0")/.." || exit 9
only=${1:-all}
B=src/binding_api.rs
W=src/wasm.rs
F=src/water_film.rs
if [ -n "$(git status --porcelain -- "$B" "$W" "$F" tests)" ]; then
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
CEIL=a_films_ceiling_selects_the_stages
PASSES=a_film_deeper_than_its_passes_stops_and_says_so
LIMIT=a_films_work_on_deep_water_has_a_limit
BUDGET=films_and_attractions_share_one_budget
lib L4_three_quarters_of_the_passes "$B" $PASSES 'const FILM_MAX_LOCAL_SUBSTEPS: u32 = 256;' 'const FILM_MAX_LOCAL_SUBSTEPS: u32 = 192;'
lib L5_twice_the_passes "$B" $PASSES 'const FILM_MAX_LOCAL_SUBSTEPS: u32 = 256;' 'const FILM_MAX_LOCAL_SUBSTEPS: u32 = 512;'
lib L6_one_part_more "$B" $PASSES 'const FILM_MAX_LOCAL_SUBSTEPS: u32 = 256;' 'const FILM_MAX_LOCAL_SUBSTEPS: u32 = 264;'
lib D1_limit_not_given "$B" $LIMIT '
        .with_work_limit(FILM_MAX_DEEP_WORK);' ';'
lib D2_twice_the_limit "$B" $LIMIT '.with_work_limit(FILM_MAX_DEEP_WORK);' '.with_work_limit(2 * FILM_MAX_DEEP_WORK);'
lib D3_half_the_limit "$B" $LIMIT '.with_work_limit(FILM_MAX_DEEP_WORK);' '.with_work_limit(FILM_MAX_DEEP_WORK / 2);'
lib D15_limit_one_more "$B" $LIMIT '.with_work_limit(FILM_MAX_DEEP_WORK);' '.with_work_limit(FILM_MAX_DEEP_WORK + 1);'
AT=the_work_on_deep_faces_has_a_limit
STEP=the_limit_on_deep_work_is_per_step_of_the_world
BACK=a_step_a_film_refuses_is_taken_back
DEEP=a_film_too_deep_to_step_says_so
FORGOTTEN=a_films_refusal_is_forgotten_by_the_next_step
IDX="a pour goes into the cell under its point and into the film it names"
BOTH="rain less evaporation is what stands, and the ledger names each part"
OPEN="an open cell drains at the critical rate in either step size"
SUBS="setSubsteps keeps to the films' cap and a world without a film takes any number"
SNAP="a water film rewinds to the same bits, in its own world and in a fresh one"
echo "ran $ran, fail $fail"
[ "$ran" = 7 ] && [ "$fail" = 0 ]
