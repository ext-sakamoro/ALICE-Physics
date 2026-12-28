#!/usr/bin/env bash
# The three far-water tests on the sources before the repair, after it, and on wrong repairs.
set -uo pipefail
export CARGO_TARGET_WASM32_WASIP1_RUNNER=wasmtime
FIX=5d6e973357a96fa91fbbdba437585f24eba8e254; OLD=a4bceea77887e0bee9899f8f49f3f1292f306d63
names="water_poured_four_billion_cells_away_is_outside a_grid_whose_cell_count_overflows_is_refused a_parcel_four_billion_cells_away_does_not_land"
bad=0
run() { # label, expected passed, target args, overflow checks
  local out p=0 f=0 n file; out=$(mktemp)
  # one process per test: a panic aborts the whole wasm process
  for n in $names; do
    file=analytic_water_film; case $n in a_parcel*) file=analytic_water_spray ;; esac
    # shellcheck disable=SC2086
    CARGO_PROFILE_DEV_OVERFLOW_CHECKS=$4 cargo test --test $file $3 -- --exact $n --nocapture >"$out" 2>&1
    local rc=$?
    grep -vE '^ *(Compiling|Downloaded|Downloading)' "$out"
    if grep -qE "^error(\[|: could not compile)" "$out"; then echo "== BUILD FAILED"; bad=1
    elif [ $rc = 0 ] && grep -q '^test result: ok. 1 passed' "$out"; then p=$((p + 1)); echo "== ok $n"
    elif [ $rc != 0 ] && grep -q 'panicked at' "$out"; then f=$((f + 1)); echo "== RED $n"
    else echo "== UNCLEAR rc $rc $n"; bad=1; fi
  done
  echo "== $1 | overflow checks $4 | passed $p failed $f | expected passed $2"
  [ "$p" = "$2" ] && [ $((p + f)) = 3 ] || { bad=1; echo "== DIFFERS"; }
}
W="--target wasm32-wasip1"
src() { git checkout -q "$1" -- src; }
src "$FIX"; run "repaired, wasm32" 3 "$W" true; run "repaired, wasm32" 3 "$W" false; run "repaired, 64 bit" 3 "" true
src "$OLD"; run "before, wasm32" 0 "$W" true; run "before, wasm32" 0 "$W" false; run "before, 64 bit" 2 "" false
fault() { # label, expected, python replacement old, new
  src "$FIX"
  python3 - "$3" "$4" <<'P'
import sys
p="src/water_film.rs"; t=open(p,encoding="utf-8").read(); assert t.count(sys.argv[1])>=1
open(p,"w",encoding="utf-8").write(t.replace(sys.argv[1],sys.argv[2]))
P
  run "$1" "$2" "$W" false
}
I='usize::try_from(cells.floor().hi).ok().filter(|&i| i < n)'
fault "index narrowed first" 1 "$I" 'Some(cells.floor().hi as usize).filter(|&i| i < n)'
fault "sign dropped" 2 "$I" 'usize::try_from(cells.floor().hi.unsigned_abs()).ok().filter(|&i| i < n)'
fault "product wraps" 2 'nx.checked_mul(nz)' 'Some(nx.wrapping_mul(nz))'
fault "product wraps in from_heights only" 2 'nx.checked_mul(nz) != Some(heights_m.len())' 'nx.wrapping_mul(nz) != heights_m.len()'
src "$FIX"
exit $bad
