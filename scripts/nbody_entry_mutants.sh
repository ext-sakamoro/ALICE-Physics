#!/usr/bin/env bash
# Mutations of the bindings' mutual attraction (src/binding_api.rs add_nbody, set_substeps and
# nbody_potential; the listed form of src/nbody.rs; src/wasm.rs), each against the test it must
# turn red. The lib and int ones go through scripts/mutant_probe.py (exact test name, base run
# first); the js ones rebuild the package and run tests/js, and are killed only when the named
# test is reported `not ok` after a clean run of the same tests. One line each:
#
#   MUT|<name>|<test>|exit=<code>|<KILLED|SURVIVED|...>|<detail>
#
# Exits 0 only when every mutation named here ran and is KILLED; stops at the first one whose
# text or test is not found. Run from the repository
# root on a clean tree (js needs node and the wasm-bindgen CLI):
#
#   bash scripts/nbody_entry_mutants.sh [lib|int|js]
#
# Author: Moroya Sakamoto
set -u
cd "$(dirname "$0")/.." || exit 9
only=${1:-all}
B=src/binding_api.rs
W=src/wasm.rs
N=src/nbody.rs
if [ -n "$(git status --porcelain -- "$B" "$W" "$N" tests)" ]; then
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
    probe "$1" "$2" "$3" "$4" "$5" --test analytic_nbody_participant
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
    if [ "$(grep "^not ok" "$logs/$1.log" | grep -cF -- "- $3")" != 0 ]; then rc=0
    elif grep -q "^# tests" "$logs/$1.log"; then rc=2
    else rc=3; fi
    report "$1" "$3" $rc "$(grep -c '^not ok' "$logs/$1.log") red"
}

ARGS=an_attractions_arguments_are_checked
RANGE=an_attraction_stays_in_range
CAP=the_attractions_of_a_world_share_one_cap
SUBS=substeps_are_refused_past_the_work_of_the_residents
TWICE=no_pair_attracts_twice
READ=an_attractions_potential_is_read_and_a_fault_closes_it

# the arguments
lib A1_lengths_not_compared "$B" $ARGS 'if a.bodies.len() != a.fixed_masses.len() {' 'if a.bodies.len() < a.fixed_masses.len() {'
lib A2_mass_of_a_dynamic_body_ignored "$B" $ARGS 'if !given.is_zero() || b.inv_mass' 'if b.inv_mass'
lib A3_softening_limit_gone "$B" $RANGE 'filter(|e| *e >= Fix128::from_ratio(1, 1024))' 'filter(|e| *e > Fix128::ZERO)'
# the bounds
lib R1_g_doubled "$B" $RANGE 'Fix128::from_int(1 << 32)' 'Fix128::from_int(1 << 33)'
lib R2_start_doubled "$B" $RANGE 'NBODY_MAX_START: Fix128 = Fix128::from_int(1 << 40)' 'NBODY_MAX_START: Fix128 = Fix128::from_int(1 << 41)'
lib R3_speed_doubled "$B" $RANGE 'NBODY_MAX_START_SPEED: Fix128 = Fix128::from_int(1 << 20)' 'NBODY_MAX_START_SPEED: Fix128 = Fix128::from_int(1 << 21)'
lib R4_spin_not_read "$B" $RANGE 'within(b.angular_velocity, NBODY_MAX_START_SPEED)' 'within(b.velocity, NBODY_MAX_START_SPEED)'
lib R5_lower_side_open "$B" $RANGE '*c <= most && *c >= -most' '*c <= most'
lib R6_product_not_bounded "$B" $RANGE 'up_to(g.checked_mul(m), NBODY_MAX_PRODUCT)?;' 'g.checked_mul(m)?;'
lib R7_pull_not_bounded "$B" $RANGE 'let pull = up_to(pull, NBODY_MAX_PULL)?;' 'let pull = pull?;'
lib R8_force_not_bounded "$B" $RANGE 'up_to(pull.checked_mul(largest), NBODY_MAX_PRODUCT)?;' ''
lib R9_pair_not_bounded "$B" $RANGE 'up_to(strength, NBODY_MAX_PRODUCT)?' 'strength?'
lib R10_energy_not_bounded "$B" $RANGE 'up_to(Some(energy), NBODY_MAX_PRODUCT)?;' ''
# the work
lib C1_weight_4 "$B" $CAP 'NBODY_PAIR_WORK: usize = 5' 'NBODY_PAIR_WORK: usize = 4'
lib C2_substeps_left_out "$B" $CAP '.checked_mul(substeps.max(1))' '.checked_mul(substeps.min(1))'
lib C3_other_residents_left_out "$B" $CAP 'nbody_work(pairs, substeps)?.checked_add(residents_work(w, substeps)?)?' 'nbody_work(pairs, substeps)?'
# `<` for `<=` can't show here: every sum is a multiple of 5 and 65536 is not
lib C4_cap_one_pair_low "$B" $SUBS 'Some(work) if work <= RESIDENT_MAX_WORK' 'Some(work) if work + NBODY_PAIR_WORK <= RESIDENT_MAX_WORK'
lib C5_only_the_last_resident "$B" $SUBS 'work = work.checked_add(nbody_work(pairs, substeps)?)?;' 'work = nbody_work(pairs, substeps)?;'
lib C6_fixed_bodies_not_counted "$B" $CAP '.checked_add(free.checked_mul(fixed)?)?;' '.checked_add(free.min(1))?;'
lib C7_set_before_the_check "$B" $SUBS '    match residents_work(w, substeps) {' '    w.config.substeps = substeps;
    match residents_work(w, substeps) {'
# one attraction for a pair
lib P1_shared_pair_taken "$B" $TWICE '|| shares_a_pair(w, &members)?' ''
lib P2_one_shared_body_is_enough "$B" $TWICE 'common.len() >= 2 &&' 'common.len() >= 1 &&'
lib P3_two_fixed_ones_are_a_pair "$B" $TWICE 'common.len() >= 2 && common.contains(&true)' 'common.len() >= 2'
# the reading
lib D1_sign_lost "$B" $READ '-(-*u).to_f64()' '(-*u).to_f64()'
lib D2_other_residents_read "$B" $READ 'if *w.participant_kinds().get(index)? != NBODY_PARTICIPANT_KIND {' 'if w.participant_kinds().get(index).is_none() {'

LIST=listed_bodies_attract_and_the_others_do_not
CHANGED=a_listed_body_that_changed_fails_the_substep
LIMIT=a_listed_body_past_the_speed_limit_fails_the_substep
STATE=a_list_is_checked_counted_and_part_of_the_state
NEXT=a_push_past_the_limit_is_refused_at_the_next_head
# the listed form
int L1_fixed_do_not_pull "$N" $LIST 'for &b in &all.fixed {' 'for &b in all.fixed.iter().take(0) {'
int L2_given_mass_ignored "$N" $LIST '                    all.fixed.push(k);
                    mass' '                    all.fixed.push(k);
                    mass.min(Fix128::ONE)'
int L3_index_for_id "$N" $CHANGED '.body_index_of(m.stable_id)
                .ok_or' '.body_index_of(m.stable_id)
                .map(|_| k)
                .ok_or'
int L4_type_not_checked "$N" $CHANGED 'Some(mass) if bodies[i].body_type != BodyType::Dynamic => {' 'Some(mass) => {'
int L5_repeated_member "$N" $STATE 'if ids.windows(2).any(|w| w[0] == w[1]) {' 'if ids.windows(2).any(|w| w[0] > w[1]) {'
int L6_mass_not_checked "$N" $STATE 'is_some_and(|mass| mass <= Fix128::ZERO)' 'is_some_and(|mass| mass < Fix128::ZERO)'
int L7_no_pair_taken "$N" $STATE 'is_none_or(|n| n == 0)' 'is_none()'
int L8_ids_not_in_the_digest "$N" $STATE '            digest = fnv(digest, &m.stable_id.to_le_bytes());
' ''
int L9_masses_not_in_the_digest "$N" $STATE '            digest = fnv_fix(digest, m.fixed_mass.unwrap_or(Fix128::ZERO));
' ''
# the speed limit
int G1_velocity_not_checked "$N" $LIMIT 'if !within_speed_limit(bodies[i].velocity)
                || !' 'if !'
int G2_spin_not_checked "$N" $LIMIT '
                || !within_speed_limit(bodies[i].angular_velocity)' ''
int G3_limit_itself_refused "$N" $LIMIT 'c <= MEMBER_SPEED_LIMIT &&' 'c < MEMBER_SPEED_LIMIT &&'
int G4_one_side_only "$N" $LIMIT ' && c >= -MEMBER_SPEED_LIMIT' ''
int G5_own_pull_not_added "$N" $LIMIT '.and_then(|dv| dv.checked_add(body.velocity))' '.map(|_| body.velocity)'
int G6_width_left_out "$N" $LIMIT '.and_then(|a| a.checked_scale(h))' '.and_then(|a| a.checked_scale(h.min(Fix128::ZERO)))'
# after a push the head and the check with the pull both refuse, so the limit itself is moved
int G7_limit_four_times_higher "$N" $NEXT 'MEMBER_SPEED_LIMIT: Fix128 = Fix128::from_int(1 << 29)' 'MEMBER_SPEED_LIMIT: Fix128 = Fix128::from_int(1 << 31)'

NEWTON="one substep of the attraction is Newton's law with its softening"
DIGEST="every argument of an attraction is in the digest, and a snapshot fits only the same one"
JSARGS="an attraction's arguments are checked and its work is capped"
KEPLER="orbits keep Kepler's third law, around a free and around a fixed sun"
if [ "$only" = all ] || [ "$only" = js ]; then
    for t in "$NEWTON" "$DIGEST" "$JSARGS" "$KEPLER"; do
        grep -qF "\"$t\"" tests/js/bindings.test.mjs \
            || { echo "error: no test in tests/js/bindings.test.mjs is named: $t" >&2; exit 9; }
    done
fi
js W1_g_and_softening_exchanged "$W" "$NEWTON" '            fixed_masses,
            g,
            softening,' '            fixed_masses,
            g: softening,
            softening: g,'
js W2_potential_of_the_first "$W" "$JSARGS" 'binding_api::nbody_potential(&self.inner, index as usize)' 'binding_api::nbody_potential(&self.inner, (index as usize).min(0))'
js W3_substeps_set_unchecked "$W" "$JSARGS" '        if binding_api::set_substeps(&mut self.inner, substeps as usize) {' '        self.inner.config.substeps = substeps as usize;
        if substeps > 0 {'
js S1_potential_not_read_back "$N" "$DIGEST" 'self.potential = get_fix(bytes, 12);' ''
js K1_softening_left_out "$B" "$KEPLER" 'let law = DirectSum::new(g, softening).ok()?;' 'let law = DirectSum::new(g, Fix128::from_ratio(1, 1 << 30)).ok()?;'
js K2_pull_read_after_the_drift "$N" "$NEWTON" 'let d = checked_sub(bodies[all.index[b]].position, bodies[all.index[a]].position)?;' 'let after = |k: usize| bodies[all.index[k]].position + bodies[all.index[k]].velocity / Fix128::from_int(64);
        let d = checked_sub(after(b), after(a))?;'
case "$only" in all) parts='lib|int|js' ;; *) parts=$only ;; esac
named=$(grep -cE "^($parts) [A-Z][0-9]+_" "scripts/$(basename "$0")")
[ "$named" -gt 0 ] || { echo "error: no mutation is named" >&2; fail=1; }
[ "$ran" = "$named" ] || { echo "error: $ran of $named mutations ran" >&2; fail=1; }
echo "mutations run: $ran of $named, logs in $logs"
exit $fail
