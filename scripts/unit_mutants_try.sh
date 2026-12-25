#!/usr/bin/env bash
# Temporary: some mutations of fluid_ground_resistance_mutants.sh against the unit tests alone.
set -euo pipefail
names=" V9_each_particle_by_itself L2_share_not_bounded L3_share_wraps L4_weight_without_the_number L5_weight_of_all L7_push_before_the_contact L9_pushes_to_one_piece V1_along_the_push_too V2_ground_stands_still V4_driven_on V7_places_moved B1_impulse_turned_round B2_not_in_the_force_of_the_solid B5_impulses_summed_before B6_no_angular_impulse B7_under_the_viscosity O2_setter_of_the_next P2_the_radius_connects_on_request P8_the_time_of_every_piece P10_no_copies_on_request P11_every_pair_on_request E3_mean_of_all_pieces "
python3 - "$names" <<'P'
import pathlib, sys
names = sys.argv[1]
p = pathlib.Path("scripts/fluid_ground_resistance_mutants.sh")
t = p.read_text(encoding="utf-8")
def one(a, b):
    global t
    assert t.count(a) == 1, a
    t = t.replace(a, b)
one('--test "$SUITE" "$2" -- --exact', '--lib ground_resistance_tests')
one('--to "$4" --base ', '--to "$4" ')
one('    local expect=()\n', f'    [[ "{names}" == *" $1 "* ]] || return 0\n    local expect=()\n')
one('[ "$count" = 47 ]', f'[ "$count" = {len(names.split())} ]')
pathlib.Path("scripts/unit_mutants_run.sh").write_text(t, encoding="utf-8")
P
bash scripts/unit_mutants_run.sh
