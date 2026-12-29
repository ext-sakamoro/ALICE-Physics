#!/usr/bin/env bash
# Mutations of the bindings' smoke entrance (src/binding_api.rs add_smoke_box, add_smoke_source,
# add_smoke_puff, their reads and the step that is taken back; src/wasm.rs), each against the
# test it must turn red. The lib ones go through scripts/mutant_probe.py (exact test name, base
# run first); the js ones rebuild the package and run tests/js, and are killed only when the
# named test is reported `not ok` after a clean run of the same tests. One line each:
#
#   MUT|<name>|<test>|exit=<code>|<KILLED|SURVIVED|...>|<detail>
#
# Exits 0 only when every mutation named here ran and is KILLED; stops at the first one whose
# text or test is not found. Run from the repository
# root on a clean tree (js needs node and the wasm-bindgen CLI):
#
#   bash scripts/smoke_entry_mutants.sh [lib|js]
#
# Author: Moroya Sakamoto
set -u
cd "$(dirname "$0")/.." || exit 9
only=${1:-all}
B=src/binding_api.rs
W=src/wasm.rs
if [ -n "$(git status --porcelain -- "$B" "$W" tests)" ]; then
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

TAKES=a_smoke_box_takes_its_sources
PUFF=a_puff_goes_into_its_cells_and_adds
SPREAD=a_puff_spreads_by_two_kappa_t
PUSH=the_first_push_is_buoyancy_less_its_pressure
WALLS=the_walls_of_a_smoke_box_take_heat
BOX=a_smoke_boxs_arguments_are_checked
ENDS=a_smoke_boxs_gravity_has_two_ends
ARGS=a_sources_and_a_puffs_arguments_are_checked
ALL=a_puff_is_all_or_nothing
BACK=a_step_the_smoke_refuses_is_taken_back

# the box
lib B1_standard_gravity "$B" $PUSH '        gravity_m_s2: -g.y,
        ..SmokeConfig::air()' '        ..SmokeConfig::air()'
lib B2_sideways_taken "$B" $ENDS 'if !g.x.is_zero() || !g.z.is_zero() || !taken.contains' 'if !taken.contains'
lib B3_lower_end_moved "$B" $ENDS '((i64, i64), i64) = ((1, 65_536), 30);' '((i64, i64), i64) = ((1, 131_072), 30);'
lib B4_upper_end_moved "$B" $ENDS '((i64, i64), i64) = ((1, 65_536), 30);' '((i64, i64), i64) = ((1, 65_536), 31);'
lib B5_cap_doubled "$B" $BOX 'SMOKE_MAX_CELLS: usize = 512;' 'SMOKE_MAX_CELLS: usize = 1024;'
lib B6_cap_met_refused "$B" $BOX 'own.checked_add(smoke_cells(w)?)? > SMOKE_MAX_CELLS' 'own.checked_add(smoke_cells(w)?)? >= SMOKE_MAX_CELLS'
lib B7_other_boxes_not_counted "$B" $BOX 'own.checked_add(smoke_cells(w)?)? > SMOKE_MAX_CELLS' 'own > SMOKE_MAX_CELLS'
lib B8_walls_take_no_heat "$B" $WALLS '    smoke.set_wall_heat_loss().ok()?;
' ''
lib B9_top_stays_closed "$B" $TAKES '    if open_top {
        smoke.set_open_top().ok()?;
    }
' ''
lib B10_top_inverted "$B" $WALLS '    if open_top {
        smoke.set_open_top()' '    if !open_top {
        smoke.set_open_top()'
lib B11_registered_untyped "$B" $TAKES 'w.add_participant_typed(smoke).ok()' 'w.add_participant(Box::new(smoke)).ok()'
lib B12_cell_doubled "$B" $SPREAD 'within(cell, 1.0)?, config' 'within(cell * 2.0, 1.0)?, config'
# sources and puffs
lib S1_heat_and_soot_exchanged "$B" $PUFF 'smoke.set_initial(i, j, k, heat, soot).ok()?;' 'smoke.set_initial(i, j, k, soot, heat).ok()?;'
lib S2_a_puff_replaces "$B" $PUFF '                    .checked_add(more)
' '                    .checked_mul(0)?
                    .checked_add(more)
'
lib S3_one_cell_too_far "$B" $PUFF '(lo[0]..hi[0]).map(move |i| [i, j, k])' '(lo[0]..=hi[0]).map(move |i| [i, j, k])'
lib S4_a_source_after_a_step "$B" $ARGS '        if smoke.steps() > 0 {
            return None;
        }
' ''
lib S5_coverage_not_limited "$B" $ARGS '        if covered > smoke.heat().quanta().len() {
            return None;
        }
' ''
lib S6_other_sources_not_added "$B" $ARGS '                    heat = heat + heat_k_per_s;
' ''
lib S7_other_soot_not_added "$B" $ARGS '                    soot = soot + soot_kg_m3_s;
' ''
lib S8_heating_limit_moved "$B" $ARGS 'SMOKE_MAX_HEATING: f64 = 3000.0;' 'SMOKE_MAX_HEATING: f64 = 3001.0;'
lib S9_puff_limit_moved "$B" $ARGS 'SMOKE_MAX_PUFF: (f64, f64) = (1000.0, 1.0);' 'SMOKE_MAX_PUFF: (f64, f64) = (1001.0, 1.0);'
lib S10_under_a_quantum_taken "$B" $ARGS '    (quanta > 0 || x.abs().to_bits() == 0).then_some((v, quanta))' '    Some((v, quanta))'
lib S11_negative_taken "$B" $ARGS '    let v = within(x, limit)?;
    if v.is_negative() {
        return None;
    }
    let quanta' '    let v = within(x, limit)?;
    let quanta'
lib S13_no_cells_taken "$B" $ARGS '(b.lo[a] < b.hi[a] && b.hi[a] <= extents[a])' '(b.lo[a] <= b.hi[a] && b.hi[a] <= extents[a])'
lib S14_full_cell_not_checked "$B" $ALL '                    .filter(|q| *q <= MAX_CELL_QUANTA)
' ''
# the reads and the step
lib W1_walls_and_left_exchanged "$B" $TAKES '            heat(left.heat_left),
            heat(s.heat_to_walls()),' '            heat(s.heat_to_walls()),
            heat(left.heat_left),'
lib W2_soot_read_as_heat "$B" $PUFF '(s.soot(), SOOT_QUANTUM_BITS)].map' '(s.soot(), HEAT_QUANTUM_BITS)].map'
lib W3_step_not_taken_back "$B" $BACK '.any(|k| [WATER_FILM_PARTICIPANT_KIND, SMOKE_PLUME_PARTICIPANT_KIND].contains(k))' '.any(|k| [WATER_FILM_PARTICIPANT_KIND].contains(k))'
# the JavaScript side
js J1_corner_exchanged "$W" "a puff fills its cells, adds to them, and leaves the others and the other box alone" 'let cells = cell_box([x0, y0, z0], [x1, y1, z1]);
        let (w, index) = (&mut self.inner, index as usize);
        binding_api::add_smoke_puff' 'let cells = cell_box([z0, y0, x0], [z1, y1, x1]);
        let (w, index) = (&mut self.inner, index as usize);
        binding_api::add_smoke_puff'
js J2_source_amounts_exchanged "$W" "a smoke box holds what its source gave less what left and what the walls took" 'add_smoke_source(w, index, cells, heat_k_per_s, soot_kg_per_m3_s)' 'add_smoke_source(w, index, cells, soot_kg_per_m3_s, heat_k_per_s)'
js J3_reads_exchanged "$W" "a puff fills its cells, adds to them, and leaves the others and the other box alone" '.map(|[heat, _]| heat)' '.map(|[_, soot]| soot)'
js J4_extents_exchanged "$W" "a puff fills its cells, adds to them, and leaves the others and the other box alone" 'let cells = [nx, ny, nz].map(|n| n as usize);' 'let cells = [ny, nx, nz].map(|n| n as usize);'
js J5_called_every_substep "$B" "a smoke box keeps the gravity it was added with, whatever the substeps" '    smoke.set_one_call_a_frame().ok()?;
' ''
case "$only" in all) parts='lib|js' ;; *) parts=$only ;; esac
named=$(grep -cE "^($parts) [A-Za-z]+[0-9_]" "scripts/$(basename "$0")")
[ "$named" -gt 0 ] || { echo "error: no mutation is named" >&2; fail=1; }
[ "$ran" = "$named" ] || { echo "error: $ran of $named mutations ran" >&2; fail=1; }
echo "mutations run: $ran of $named, logs in $logs"
exit $fail
