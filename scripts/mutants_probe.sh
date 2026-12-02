#!/usr/bin/env bash
# The counts of a candidate piece of a night's range, for `mutants_nightly.py split`: the mutants of base..commit on
# each axis, counted on that commit's tree the way the plan step counts a range (the same `select` of this run's
# scripts, the same listing, this run's exclusion table laid over the tree). Prints `default=N features=M`.
# The tree is a copy of the commit's files in a temporary directory, removed at the end: the plan step's own
# checkout is not touched.
#
# usage: mutants_probe.sh <base> <commit>   (run from the root of the run's own checkout)
set -euo pipefail
base=$1
commit=$2
root=$(pwd)
tools="$root/scripts"
tree=$(mktemp -d)
work=$(mktemp -d)
trap 'rm -rf "$tree" "$work"' EXIT
git -C "$root" archive "$commit" | tar -x -C "$tree"
mkdir -p "$tree/.cargo"
cp "$root/.cargo/mutants.toml" "$tree/.cargo/mutants.toml"
git -C "$root" diff "$base" "$commit" -- src tests Cargo.toml > "$work/change.diff"
cd "$tree"
out=()
for axis in "default=" "features=parallel,gpu-solver-bridge,simd"; do
  n=0
  name="${axis%%=*}"
  if [ -s "$work/change.diff" ]; then
    python3 "$tools/mutants_nightly.py" select --tools "$tools" --root "$PWD" --range "$base..$commit" --diff "$work/change.diff" \
      --features "${axis#*=}" --out "$work/planned.diff" --env-out "$work/select.env" > /dev/null
    if [ -s "$work/planned.diff" ]; then
      cargo mutants --list --in-diff "$work/planned.diff" > "$work/listed.txt"
      n=$(grep -c . "$work/listed.txt" || true)
    fi
  fi
  out+=("$name=$n")
done
echo "${out[*]}"
