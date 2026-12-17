#!/usr/bin/env bash
# The Fix128 product of two pairs at once (src/math.rs `mul_two`) in the form wasm32 runs with simd128, through wasmtime:
# - each lane has the bits of the product of its own pair (a unit test that counts what it compared);
# - the pinned mpm2d run, whose transfer steps go through it, ends at the bits every other target gives, and every
#   mpm2d suite passes with the vector form in the stencil, the stress and both transfers;
# - three mutations of the vector form are red on the unit test's own assertion: lane 1 is not rounded, lane 1 takes a
#   word of lane 0's factor, the carry of the rounding is dropped. A build that does not run the vector form passes
#   them all, so their red is also the proof that it ran.
# The source file is restored byte for byte, also when the script is stopped.
#
#   bash scripts/wasm_two_products.sh      (needs the wasm32-wasip1 target, wasmtime, python3)
#
# Author: Moroya Sakamoto
set -euo pipefail
cd "$(dirname "$0")/.."
for tool in wasmtime cargo python3; do
    command -v "$tool" > /dev/null || { echo "error: $tool not found" >&2; exit 1; }
done
export RUSTFLAGS="${RUSTFLAGS:-} -C target-feature=+simd128"
export CARGO_TARGET_WASM32_WASIP1_RUNNER="wasmtime"
file=src/math.rs
tmp="$(mktemp -d)"
cp "$file" "$tmp/was"
restore() { cp "$tmp/was" "$file"; }
trap 'restore; rm -rf "$tmp"' EXIT
trap 'exit 130' INT TERM

unit=math::tests::mul_two_gives_each_lane_the_bits_of_its_own_product
said="a lane differs from its own product"
run() { # log name, cargo test arguments...
    local log="$tmp/$1"
    shift
    cargo test --locked --profile ci-test --features mpm2d --target wasm32-wasip1 "$@" > "$log" 2>&1
}
one_passed() { # log name
    grep -qE '^test result: ok\. 1 passed; 0 failed' "$tmp/$1" || { tail -40 "$tmp/$1"; echo "error: $1: not exactly one test passed" >&2; exit 1; }
}

run unit --lib "$unit" -- --exact --nocapture || { tail -40 "$tmp/unit"; exit 1; }
one_passed unit
echo "PASS unit $(grep -oE 'compared [0-9]+ pairs' "$tmp/unit" || { echo "error: the unit test did not say what it compared" >&2; exit 1; })"
run golden --test determinism_golden determinism_mpm2d_walls -- --exact --nocapture || { tail -40 "$tmp/golden"; exit 1; }
one_passed golden
echo "PASS golden $(grep -oE 'mpm2d walls: [0-9a-f]+' "$tmp/golden")"
# every mpm2d suite, since the step's stencil, stress and transfers take two products at once: each target must run
# at least one test and fail none (ignored tests stay ignored)
for target in analytic_mpm2d analytic_mpm2d_implicit analytic_mpm2d_mass analytic_mpm2d_walls analytic_mpm2d_plastic \
    analytic_mpm2d_wall_corner physics_semantics_id; do
    run "$target" --test "$target" || { tail -40 "$tmp/$target"; echo "error: $target failed" >&2; exit 1; }
    line=$(grep -E '^test result: ok\. [1-9][0-9]* passed; 0 failed' "$tmp/$target") || { tail -20 "$tmp/$target"; echo "error: $target ran no test" >&2; exit 1; }
    echo "PASS $target: ${line#test result: }"
done

red=0
mutant() { # name, text, replacement
    python3 - "$file" "$2" "$3" <<'P'
import sys
path, old, new = sys.argv[1:]
text = open(path, encoding="utf-8").read()
if text.count(old) != 1:
    sys.exit(f"error: {text.count(old)} places to mutate, not 1: {old}")
open(path, "w", encoding="utf-8").write(text.replace(old, new))
P
    if run "$1" --lib "$unit" -- --exact --nocapture; then
        echo "error: mutant $1 survived" >&2
        exit 1
    fi
    grep -q "$said" "$tmp/$1" || { tail -40 "$tmp/$1"; echo "error: mutant $1 failed, not on the test's own assertion" >&2; exit 1; }
    echo "RED $1"
    red=$((red + 1))
    restore
}
mutant lane_1_not_rounded 'let low = add(low, one);' 'let low = add(low, v128_and(one, u64x2(1, 0)));'
mutant lane_1_takes_a_word_of_lane_0 'i32x4_shuffle::<1, 3, 1, 3>(bl, bl)' 'i32x4_shuffle::<1, 1, 1, 1>(bl, bl)'
mutant rounding_carry_dropped 'v128_and(i64x2_eq(low, i64x2_splat(0)), one)' 'i64x2_splat(0)'
cmp -s "$file" "$tmp/was" || { echo "error: $file not restored" >&2; exit 1; }
[ "$red" -eq 3 ] || { echo "error: $red of 3 mutants red" >&2; exit 1; }
echo "wasm two products: the lane test, the golden and 7 mpm2d suites passed, $red of 3 mutants red"
