#!/usr/bin/env bash
# One mutation of the box boundary layout (Fluid::box_boundary, Fluid::lattice_cells), of the
# Fix128 product's rounding the layout depends on, and of the dam-break scene's row count per
# oracle, each run through scripts/mutant_probe.py against
# the test it must turn red (filter = the exact test name, with a base run first). Prints one
# line per mutation:
#
#   MUT|<name>|<test>|exit=<code>|<KILLED|SURVIVED|UNVIABLE|NOTHING|BAD_MUTATION|BASE_FAILED|NOT_RESTORED>
#
# and exits 0 only when every mutation is KILLED. Run from the repository root on a clean
# tree (the probe restores each file from its own copy):
#
#   bash scripts/fluid_box_boundary_mutants.sh
#
# Author: Moroya Sakamoto
set -u
cd "$(dirname "$0")/.." || exit 9
if [ -n "$(git status --porcelain -- src/fluid.rs src/math.rs tests/analytic_fluid_dam_break.rs)" ]; then
    echo "refusing: src/fluid.rs, src/math.rs or tests/analytic_fluid_dam_break.rs has uncommitted changes" >&2
    exit 9
fi

verdict() {
    case "$1" in
        0) echo KILLED ;; 2) echo SURVIVED ;; 3) echo UNVIABLE ;; 4) echo NOTHING ;;
        5) echo BAD_MUTATION ;; 6) echo BASE_FAILED ;; 7) echo NOT_RESTORED ;; *) echo "EXIT_$1" ;;
    esac
}
fail=0
probe() { # name file test-target test from to
    python3 scripts/mutant_probe.py --file "$2" --from "$5" --to "$6" --base \
        -- --locked --profile ci-test --test "$3" "$4" -- --exact > "/tmp/mut-$1.log" 2>&1
    local rc=$?
    echo "MUT|$1|$3::$4|exit=$rc|$(verdict "$rc")"
    [ "$rc" = 0 ] || fail=1
}
F=src/fluid.rs
B=analytic_fluid_box_boundary
TANK=every_face_of_the_dam_break_tank_has_its_shells_half_a_spacing_out
WIDE=both_max_side_walls_of_a_wider_tank_have_their_shells_half_a_spacing_out
SHORT=sides_one_unit_short_of_whole_keep_their_cells
TIE=a_side_exactly_half_a_spacing_over_takes_the_lower_count
WHOLE=a_box_of_whole_spacings_keeps_its_layout
NEAR='if i >= n && lo + Fix128::from_int(n) * spacing != hi {'

# the shells beyond max are laid from min (the layout before the fix)
probe M06_max_shells_from_min "$F" "$B" "$TANK" "$NEAR" 'if false {'
# only the x walls are laid from max
probe M07_max_from_max_on_x_only "$F" "$B" "$WIDE" \
    '                            along(min.z, max.z, nz, k),' '                            at(min.z, k),'
# the max-side shells sit a whole spacing out instead of half
probe M08_whole_spacing_out "$F" "$B" "$TANK" '                at(hi, i - n)' '                at(hi, i - n) + half * spacing'
# the min-side shells are laid from max too (inside the box)
probe M09_min_shells_from_max "$F" "$B" "$WHOLE" '                at(lo, i)' '                if i < 0 { at(hi, i) } else { at(lo, i) }'
# a whole box laid from max a whole spacing out. (Removing the whole-box branch instead is an
# equivalent mutant: when lo + n s == hi, at(hi, i - n) == at(lo, i) exactly, so it moves
# nothing.)
probe M10_whole_box_from_max_a_spacing_out "$F" "$B" "$WHOLE" '                at(lo, i)' \
    '                if i >= n { at(hi, i - n) + spacing } else { at(lo, i) }'
# the max mapping applied only where the other axis is inside its cells (corners from min)
probe M11_corners_from_min "$F" "$B" "$TANK" \
    '                            along(min.x, max.x, nx, i),' \
    '                            if (0..nz).contains(&k) { along(min.x, max.x, nx, i) } else { at(min.x, i) },'
# counting the cells that fit instead of the nearest count
probe M12_floor_count "$F" "$B" "$SHORT" '        if r + r > spacing {' '        if false {'
# a tie takes the upper count
probe M13_tie_up "$F" "$B" "$TIE" '        if r + r > spacing {' '        if r + r >= spacing {'
# the product drops the bits below a unit instead of rounding them half to even: the layout's
# odd-spacing ties then all round down, which only the tie that rounds up can see
OVER=an_overshoot_just_under_half_a_spacing_keeps_the_box_empty
probe M15_mul_truncates src/math.rs "$B" "$OVER" '        round_nearest_even(hi, lo, dropped)' \
    '        { let _ = dropped; Fix128 { hi, lo } }'
# the scene counts its water rows by what fits while the boundary counts the nearest
probe M14_scene_floor_count tests/analytic_fluid_dam_break.rs analytic_fluid_dam_break \
    the_water_meets_every_wall_one_spacing_from_its_first_shell \
    '    let count = |extent: Fix128| -> i64 { Fluid::lattice_cells(Fix128::ZERO, extent, s) };' \
    '    let count = |extent: Fix128| -> i64 { let mut k = 0; while s * Fix128::from_int(k + 1) <= extent { k += 1; } k };'

exit "$fail"
