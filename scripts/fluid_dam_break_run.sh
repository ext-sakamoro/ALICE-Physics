#!/usr/bin/env bash
# Runs the dam-break oracle (tests/analytic_fluid_dam_break.rs) on the unchanged source and on
# two mutated copies, in parallel, then the periodic and grid mutants. Each mutated build must
# turn the ignored oracle red: gravity halved, and the pressure solve's position correction
# dropped. Writes one log per part to OUT (default ./dam-break-out) and a STATUS file.
#
# run: bash scripts/fluid_dam_break_run.sh [OUT]
set -u
cd "$(dirname "$0")/.." || exit 9
OUT=${1:-dam-break-out}
mkdir -p "$OUT"
ST="$OUT/STATUS"
: > "$ST"
F=src/fluid.rs
if ! git diff --quiet || ! git diff --cached --quiet; then
    echo "the tree has uncommitted changes" >&2
    exit 6
fi
note() { echo "$* $(date +%s)" >> "$ST"; }

# 0. the checks the CI runs on this change, before anything long
cargo clippy --all-targets -- -D warnings > "$OUT/clippy.log" 2>&1
note "CLIPPY $?"
cargo test --release --test analytic_fluid_dam_break > "$OUT/probe.log" 2>&1
note "PROBE_TEST $?"
cargo test --release --lib fluid:: > "$OUT/lib.log" 2>&1
note "LIB $?"
python3 scripts/g2_comparisons.py > "$OUT/g2.log" 2>&1
note "G2 $?"

build() { # name: build the oracle binary from the current source, copy it to OUT/bin_name
    cargo test --release --test analytic_fluid_dam_break --no-run --message-format=json \
        > "$OUT/build_$1.json" 2> "$OUT/build_$1.log" || { note "BUILD_FAILED $1"; return 1; }
    local exe
    exe=$(python3 -c 'import json,sys
for l in open(sys.argv[1]):
    try: m=json.loads(l)
    except ValueError: continue
    if m.get("reason")=="compiler-artifact" and m.get("executable") and m["target"]["name"]=="analytic_fluid_dam_break": print(m["executable"])' "$OUT/build_$1.json" | tail -1)
    [ -n "$exe" ] || { note "NO_EXE $1"; return 1; }
    cp "$exe" "$OUT/bin_$1"
    note "BUILT $1"
}
mutate() { # from to: replace exactly one occurrence in src/fluid.rs
    python3 - "$1" "$2" <<'PY' || exit 8
import sys
p = "src/fluid.rs"; t = open(p).read(); a, b = sys.argv[1], sys.argv[2]
assert t.count(a) == 1, f"{t.count(a)} matches: {a}"
open(p, "w").write(t.replace(a, b))
PY
}

build base || exit 1
cp "$F" "$OUT/fluid.rs.orig"
mutate '            self.velocities[i] = self.velocities[i] + self.config.gravity * dt;' \
       '            self.velocities[i] = self.velocities[i] + self.config.gravity * dt / Fix128::from_int(2);'
build grav
cp "$OUT/fluid.rs.orig" "$F"
mutate '                *p = *p + *c;' '                *p = *p + *c * Fix128::ZERO;'
build press
cp "$OUT/fluid.rs.orig" "$F"
git diff --quiet || { note "TREE_NOT_CLEAN"; exit 7; }

for v in base grav press; do
    [ -x "$OUT/bin_$v" ] || continue
    (
        start=$(date +%s)
        "$OUT/bin_$v" --ignored --exact reservoir_height_follows_the_measured_dam_break_and_converges \
            --nocapture > "$OUT/run_$v.log" 2>&1
        rc=$?
        note "EXIT $v $rc $(( $(date +%s) - start ))s"
    ) &
done

# the periodic and grid mutants alongside (each its own build of the library)
bash scripts/fluid_periodic_mutants.sh > "$OUT/mutants.log" 2>&1
note "MUTANTS $?"
wait
note "ALLDONE"
