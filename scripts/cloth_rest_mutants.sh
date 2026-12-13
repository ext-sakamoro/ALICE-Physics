#!/usr/bin/env bash
# Mutations for the cloth constraint rest values a world snapshot carries
# (src/cloth.rs restore_constraint_rest, src/solver/world_snapshot.rs r_cloth),
# each run through scripts/mutant_probe.py against the test it must turn red
# (exact name, base run first):
# - the edge rest lengths are not put back (the reader keeps lengths measured
#   on the positions at the snapshot);
# - the bend rest angles are not put back;
# - the self-contact rest shape is not put back;
# - a cloth with no rest positions is refused again (rn != n).
# Prints one line per probe:
#
#   MUT|<name>|<test>|exit=<code>|<KILLED|SURVIVED|UNVIABLE|NOTHING|BAD_MUTATION|BASE_FAILED|NOT_RESTORED>
#
# and exits 0 only when every probe is KILLED and 4 lines were printed. Run
# from the repository root:
#
#   bash scripts/cloth_rest_mutants.sh
#
# Author: Moroya Sakamoto
set -u
cd "$(dirname "$0")/.." || exit 9

verdict() {
    case "$1" in
        0) echo KILLED ;; 2) echo SURVIVED ;; 3) echo UNVIABLE ;; 4) echo NOTHING ;;
        5) echo BAD_MUTATION ;; 6) echo BASE_FAILED ;; 7) echo NOT_RESTORED ;; *) echo "EXIT_$1" ;;
    esac
}
fail=0
count=0
probe() { # name file test from to cargo-args...
    local name=$1 file=$2 test=$3 from=$4 to=$5
    shift 5
    python3 scripts/mutant_probe.py --file "$file" --from "$from" --to "$to" --base \
        -- --locked --profile ci-test "$@" "$test" -- --exact > "/tmp/mut-$name.log" 2>&1
    local rc=$?
    echo "MUT|$name|$test|exit=$rc|$(verdict "$rc")"
    count=$((count + 1))
    [ "$rc" = 0 ] || fail=1
}

T=a_cloth_without_rest_positions_round_trips
probe C1_edge_rest_remeasured src/cloth.rs "$T" \
    '            c.rest_length = rest_length;' \
    '            let _ = rest_length;' \
    --test world_snapshot_cloth_rest
probe C2_bend_rest_dropped src/cloth.rs "$T" \
    $'            c.rest_angle = rest_angle;\n            c.rest_signed = rest_signed;' \
    $'            let _ = (rest_angle, rest_signed);' \
    --test world_snapshot_cloth_rest
probe C3_contact_rest_dropped src/cloth.rs "$T" \
    '        self.contact_rest = contact_rest;' \
    '        drop(contact_rest);' \
    --test world_snapshot_cloth_rest
probe C4_no_rest_refused src/solver/world_snapshot.rs "$T" \
    '    if rn != 0 && rn != n {' \
    '    if rn != n {' \
    --test world_snapshot_cloth_rest

if [ "$count" != 4 ]; then
    echo "MUT-COUNT|$count of 4"
    fail=1
fi
exit "$fail"
