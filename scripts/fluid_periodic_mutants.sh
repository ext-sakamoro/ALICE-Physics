#!/usr/bin/env bash
# One mutation per oracle of tests/analytic_fluid_periodic.rs and of the neighbour grid's
# growth (src/fluid.rs grid_tests), each run through
# scripts/mutant_probe.py against the oracle it must turn red (filter = the exact test
# name, with a base run first). Prints one line per mutation:
#
#   MUT|<name>|<test>|exit=<code>|<KILLED|SURVIVED|UNVIABLE|NOTHING|BAD_MUTATION|BASE_FAILED|NOT_RESTORED>
#
# and exits 0 only when every mutation is KILLED. Run from the repository root:
#
#   bash scripts/fluid_periodic_mutants.sh
#
# Author: Moroya Sakamoto
set -u
cd "$(dirname "$0")/.." || exit 9

T=analytic_fluid_periodic
F=src/fluid.rs
verdict() {
    case "$1" in
        0) echo KILLED ;; 2) echo SURVIVED ;; 3) echo UNVIABLE ;; 4) echo NOTHING ;;
        5) echo BAD_MUTATION ;; 6) echo BASE_FAILED ;; 7) echo NOT_RESTORED ;; *) echo "EXIT_$1" ;;
    esac
}
fail=0
probe() { # name test from to
    python3 scripts/mutant_probe.py --file "$F" --from "$3" --to "$4" --base \
        -- --locked --profile ci-test --test "$T" "$2" -- --exact > "/tmp/mut-$1.log" 2>&1
    local rc=$?
    echo "MUT|$1|$2|exit=$rc|$(verdict "$rc")"
    [ "$rc" = 0 ] || fail=1
}

# periodic images are never generated
probe M1_no_images a_lattice_filling_a_fully_periodic_box_has_one_density \
    'if sx.is_zero() && sy.is_zero() && sz.is_zero() {' 'if true {'
# positions are never brought back into [lo, hi)
probe M2_no_wrap a_block_across_the_seam_ends_as_the_same_block_away_from_it \
    $'        self.wrap_periodic();\n    }' '    }'
probe M2_no_wrap_stream a_uniform_stream_through_the_seam_stays_uniform_and_inside_the_period \
    $'        self.wrap_periodic();\n    }' '    }'
# only one copy per axis (a period shorter than h needs several)
probe M3_one_copy_per_axis a_period_shorter_than_the_kernel_radius_gives_the_same_lattice_density \
    $'            out.push(s);\n            s = s + l;' $'            out.push(s);\n            break;'
# the density leaves out the particle itself (the control's 17/33 becomes 106/330)
probe M4_no_self_density the_same_lattice_without_periodic_axes_has_thinner_faces \
    'density = density + self.config.particle_mass * poly6(r_sq, h);' \
    'if j != i { density = density + self.config.particle_mass * poly6(r_sq, h); }'
# an empty range is accepted as a period
probe M5_empty_range_accepted an_empty_or_reversed_range_is_not_a_period \
    '        if hi > lo {' '        if hi >= lo {'
# an image is placed at the unshifted position
probe M6_image_unshifted two_particles_across_the_seam_push_each_other_apart_equally \
    'self.predicted_point(e) + shift' 'self.predicted_point(e)'
# the terms after the solve (XSPH, cohesion, vorticity) read an image unshifted
probe M7_post_solve_image_unshifted two_particles_across_the_seam_push_each_other_apart_equally \
    'self.positions[self.entry_base(j)] + self.entry_shift(j)' 'self.positions[self.entry_base(j)]'

# library tests in src/fluid.rs (module::test): the grid's growth and the wrap
probe_lib() { # name test from to
    python3 scripts/mutant_probe.py --file "$F" --from "$3" --to "$4" --base \
        -- --locked --profile ci-test --lib "fluid::$2" -- --exact > "/tmp/mut-$1.log" 2>&1
    local rc=$?
    echo "MUT|$1|$2|exit=$rc|$(verdict "$rc")"
    [ "$rc" = 0 ] || fail=1
}
# the grid grows to half of what the entries need
probe_lib G1_grid_too_small grid_tests::a_block_beyond_the_initial_extent_gets_one_lattice_cell_per_grid_cell \
    '                m = m.max(c + 1).max(-c);' '                m = m.max((c + 1) / 2).max(-c / 2);'
# the periodic images are left out of the grid's bounds
probe_lib G2_images_out_of_bounds grid_tests::periodic_images_are_inside_the_grown_grid \
    'let entries = n + self.boundary.len() + self.images.len();' 'let entries = n + self.boundary.len();'
# wrapping acts on the x axis only
probe_lib X5_wrap_x_only periodic_tests::wrapping_acts_on_every_periodic_axis_each_with_its_own_range \
    'for (axis, range) in self.config.periodic.iter().enumerate() {' 'for (axis, range) in self.config.periodic.iter().enumerate().take(1) {'

exit "$fail"
