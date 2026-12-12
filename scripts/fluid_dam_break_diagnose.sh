#!/usr/bin/env bash
# Runs the three diagnosis arms of tests/analytic_fluid_dam_break.rs (diagnose_arm_a/b/c, n = 22)
# in parallel from one build and writes one log per arm and a STATUS file to OUT.
#
# run: bash scripts/fluid_dam_break_diagnose.sh [OUT]
set -u
cd "$(dirname "$0")/.." || exit 9
OUT=${1:-dam-break-diagnose}
mkdir -p "$OUT"
ST="$OUT/STATUS"
: > "$ST"
note() { echo "$* $(date +%s)" >> "$ST"; }

cargo test --release --test analytic_fluid_dam_break --no-run --message-format=json > "$OUT/build.json" 2> "$OUT/build.log"; rc=$?
note "BUILD $rc"
[ "$rc" = 0 ] || exit 1
exe=$(python3 -c 'import json,sys
for l in open(sys.argv[1]):
    try: m=json.loads(l)
    except ValueError: continue
    if m.get("reason")=="compiler-artifact" and m.get("executable") and m["target"]["name"]=="analytic_fluid_dam_break": print(m["executable"])' "$OUT/build.json" | tail -1)
[ -n "$exe" ] || { note "NO_EXE"; exit 1; }
note "BUILT"
for arm in a_scene_defaults b_iterations_x4 c_substeps_x2; do
    (
        start=$(date +%s)
        note "START $arm"
        "$exe" --ignored --exact "diagnose_arm_$arm" --nocapture > "$OUT/arm_${arm%%_*}.log" 2>&1; rc=$?
        note "EXIT $arm $rc $(( $(date +%s) - start ))s"
    ) &
done
wait
note "ALLDONE"
