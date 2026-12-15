#!/usr/bin/env bash
# Mutations of the mpm2d wall rule (feature mpm2d): the rule is continuous in the node's
# distance (`v·n >= −max(d, 0)/dt` at every node of the shell), so each probe brings back one way
# it was or could be discontinuous or mis-scaled and runs the test that must turn red:
# - W1 the sign test restored (a node has a normal only where the distance is <= 0): the one-step
#   pair of walls moved by ±1e-7 m sends the nodes on the wall's line to either side;
# - W2 max(d, 0) replaced by d (a node in the wall is pushed out at −d/dt): a frictionless flat
#   wall is no longer the ground;
# - W3 the shell's width 0 (only nodes strictly inside the wall are ruled): as W1;
# - W4 the step `dt` replaced by the frame time 1/60 s in the bound: a body thrown at 1 m/s is
#   slowed while it is still far from the wall;
# - W1c the sign test again, on the per-push corner scene (its walls a nanometre inside the
#   node lines): the block goes into the solid;
# - W5 Coulomb's cut charged on the whole normal speed `μ |v·n|` instead of the part removed: a
#   body sliding and closing on a wall whose surface is just below a node row gets more
#   tangential impulse than `μ` times the normal one;
# - W6 the CFL refusal dropped: a particle faster than the shell per step is stepped;
# - W7 the step reports the largest node speed instead of the largest particle speed;
# - W8 the CFL check reads only the first particle;
# - W9 the CFL check runs after the particles are written (the refused step changes the world);
# - W10 restore does not refuse a particle with det F <= 0.
# Each probe goes through scripts/mutant_probe.py (exact test name, base run first) and prints
#   MUT|<name>|<test>|exit=<code>|<KILLED|SURVIVED|...>
# and the script exits 0 only when every probe is KILLED and 11 lines were printed.
#
#   bash scripts/wall_rule_mutants.sh
#
# Author: Moroya Sakamoto
set -u
cd "$(dirname "$0")/.." || exit 9

verdict() {
    case "$1" in
        0) echo KILLED ;; 2) echo SURVIVED ;; 3) echo UNVIABLE ;; 4) echo NOTHING ;;
        5) echo BAD_MUTATION ;; 6) echo BASE_FAILED ;; 7) echo NOT_RESTORED ;; 8) echo KILLED_BY_OTHER_PANIC ;; *) echo "EXIT_$1" ;;
    esac
}
fail=0
count=0
probe() { # name test from to
    local name=$1 test=$2 from=$3 to=$4
    python3 scripts/mutant_probe.py --file src/mpm2d.rs --from "$from" --to "$to" --base \
        -- --locked --profile ci-test --features mpm2d --test analytic_mpm2d_walls "$test" -- --exact \
        > "/tmp/mut-$name.log" 2>&1
    local rc=$?
    echo "MUT|$name|$test|exit=$rc|$(verdict "$rc")"
    count=$((count + 1))
    [ "$rc" = 0 ] || fail=1
}

probe W1_sign_test the_wall_rule_moves_by_the_field_change_in_one_step \
    '                if distance >= shell {' \
    '                if distance > Fix128::ZERO {'
probe W2_max_d_zero a_flat_frictionless_wall_is_the_ground \
    '    let bound = if d > Fix128::ZERO {' \
    '    let bound = if d > Fix128::from_int(-1000) {'
probe W3_shell_zero the_wall_rule_moves_by_the_field_change_in_one_step \
    'pub const WALL_SHELL: (i64, i64) = (3, 2);' \
    'pub const WALL_SHELL: (i64, i64) = (0, 2);'
probe W4_frame_time a_body_thrown_at_a_wall_is_not_slowed_before_it_is_near \
    '        -(d / dt)' \
    '        -(d * Fix128::from_int(60))'

probe W1c_sign_test_corner a_block_pulled_into_a_corner_just_inside_the_node_lines_stays_within_its_ratchet \
    '                if distance >= shell {' \
    '                if distance > Fix128::ZERO {'
probe W5_friction_full_vn friction_takes_mu_times_the_removed_normal_speed \
    '        let cut = friction * removed;' \
    '        let cut = friction * (-vn);'
probe W6_no_cfl_refusal a_particle_faster_than_the_shell_per_step_is_refused_and_changes_nothing \
    '            return Err(Mpm2dError::CflExceeded { particle: k });' \
    '            let _ = k;'
probe W7_reports_node_max the_step_reports_the_fastest_particle_not_a_node \
    '        let (fastest_sq, too_fast) = fastest_particle(&next, self.cfl_reach());' \
    '        let (_particles_sq, too_fast) = fastest_particle(&next, self.cfl_reach()); let fastest_sq = gv.iter().zip(&gm).filter(|(_, m)| **m != Fix128::ZERO).map(|(v, _)| v[0] * v[0] + v[1] * v[1]).max().unwrap_or(Fix128::ZERO);'
probe W8_first_particle_only a_particle_faster_than_the_shell_per_step_is_refused_and_changes_nothing \
    '    for (k, p) in particles.iter().enumerate() {' \
    '    for (k, p) in particles.iter().take(1).enumerate() {'
probe W9_check_after_write a_particle_faster_than_the_shell_per_step_is_refused_and_changes_nothing \
    $'        if let Some(k) = too_fast {\n            return Err(Mpm2dError::CflExceeded { particle: k });\n        }\n        self.particles = next;' \
    $'        self.particles = next;\n        if let Some(k) = too_fast {\n            return Err(Mpm2dError::CflExceeded { particle: k });\n        }'

probe W10_no_restore_det_guard a_snapshot_with_an_inverted_particle_is_refused \
    '            .position(|p| det(p.f) <= Fix128::ZERO)' \
    '            .position(|_| false)'

if [ "$count" != 11 ]; then
    echo "MUT-COUNT|$count of 11"
    fail=1
fi
exit "$fail"
