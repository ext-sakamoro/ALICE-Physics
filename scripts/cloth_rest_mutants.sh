#!/usr/bin/env bash
# Mutations for the cloth constraint rest values a world snapshot carries
# (src/cloth.rs restore_constraint_rest, src/solver/world_snapshot.rs r_cloth),
# each run through scripts/mutant_probe.py against the test it must turn red
# (exact name, base run first):
# - the edge rest lengths are not put back (the reader keeps lengths measured
#   on the positions at the snapshot);
# - the bend rest angles are not put back;
# - the self-contact rest shape is not put back;
# - a cloth with no rest positions is refused again (rn != n);
# - only the signed bend rest angle is not put back (the fold branch reads it);
# - the fold branch is never taken (the folded-hinge scene must reach it);
# - a stored bend list naming other quads is accepted;
# - a stored self-contact rest shape of another length is accepted;
# - a tethered cloth with no rest positions is accepted.
# Prints one line per probe:
#
#   MUT|<name>|<test>|exit=<code>|<KILLED|SURVIVED|UNVIABLE|NOTHING|BAD_MUTATION|BASE_FAILED|NOT_RESTORED>
#
# and exits 0 only when every probe is KILLED and 9 lines were printed. Run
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
F=a_folded_hinge_reaches_the_fold_branch_and_round_trips
probe C2b_signed_rest_dropped src/cloth.rs "$F" \
    '            c.rest_signed = rest_signed;' \
    '            let _ = rest_signed;' \
    --test world_snapshot_cloth_rest
probe C5_fold_branch_never_taken src/cloth.rs "$F" \
    '        self.solve_bend(dt, true);' \
    '        self.solve_bend(dt, false);' \
    --test world_snapshot_cloth_rest
probe C6_bend_quads_unchecked src/cloth.rs a_stored_bend_naming_another_quad_is_refused_by_name \
    '        let same_bends = bends.len() == self.bend_constraints.len()' \
    '        let same_bends = true || bends.len() == self.bend_constraints.len()' \
    --test world_snapshot_cloth_rest
probe C7_contact_length_unchecked src/cloth.rs a_stored_contact_rest_shape_of_another_length_is_refused_by_name \
    '        if !same_edges || !same_bends || contact_rest.len() != self.positions.len() {' \
    '        if !same_edges || !same_bends {' \
    --test world_snapshot_cloth_rest
probe C8_tether_without_rest_read src/solver/world_snapshot.rs a_tethered_cloth_without_rest_positions_is_refused \
    '    if tether.is_some() && rn == 0 {' \
    '    if false && tether.is_some() && rn == 0 {' \
    --test world_snapshot_cloth_rest

if [ "$count" != 9 ]; then
    echo "MUT-COUNT|$count of 9"
    fail=1
fi
exit "$fail"
