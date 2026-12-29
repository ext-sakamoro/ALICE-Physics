#!/usr/bin/env bash
# Mutations of the refusals of the direct-sum attraction (src/nbody.rs), each against the test
# of tests/analytic_nbody.rs it must turn red, through scripts/mutant_probe.py (exact test name,
# base run first). One line each:
#
#   MUT|<name>|<test>|exit=<code>|<last line of the probe>
#
# Exits 0 only when every mutation named here ran and was killed by its test. Run from the
# repository root on a clean tree:
#
#   bash scripts/nbody_refusal_mutants.sh
#
# Author: Moroya Sakamoto
set -u
cd "$(dirname "$0")/.." || exit 9
N=src/nbody.rs
P=src/world_participant.rs
if [ -n "$(git status --porcelain -- "$N" "$P" tests/analytic_nbody.rs)" ]; then
    echo "refusing: a file this script mutates or runs has uncommitted changes" >&2
    exit 9
fi
log=$(mktemp)
ran=0
fail=0
mut() { # name file test from to
    python3 scripts/mutant_probe.py --file "$2" --from="$4" --to="$5" --base \
        -- --locked --profile ci-test --test analytic_nbody "$3" -- --exact > "$log" 2>&1
    local code=$?
    echo "MUT|$1|$3|exit=$code|$(tail -1 "$log")"
    ran=$((ran + 1))
    [ "$code" = 0 ] || { fail=$((fail + 1)); tail -15 "$log"; }
}
first=a_refused_first_half_kick_leaves_the_world_as_it_was
second=a_refused_second_half_kick_says_that_the_world_was_written
sums=a_sum_over_bodies_out_of_range_is_refused_by_name
kick=a_refused_kick_changes_no_velocity_at_all
ends=an_energy_or_a_momentum_out_of_range_is_refused_by_name
verlet=a_refused_verlet_step_changes_nothing

mut S1-first-half-silent "$N" "$first" '.map_err(refused(HalfKick::First))?' '.unwrap_or(0)'
mut S2-second-half-silent "$N" "$second" '.map_err(refused(HalfKick::Second))?;' '.ok();'
mut S3-halves-swapped "$N" "$second" 'refused(HalfKick::Second)' 'refused(HalfKick::First)'
mut S4-second-half-says-nothing-written "$P" "$second" 'half: HalfKick::First,' 'half: HalfKick::First | HalfKick::Second,'
mut K1-sum-on-the-first "$N" "$sums" 'out[i].checked_add(on_i)?' 'out[i] + on_i'
mut K2-sum-on-the-second "$N" "$sums" 'out[j].checked_sub(on_j)?' 'out[j] - on_j'
mut K3-potential-sum "$N" "$sums" '.and_then(|depth| total.checked_sub(depth))' '.map(|depth| total - depth)'
# `d.checked_scale(s?)?` has no fault: with G and s in range |d s| is at most G or s
mut K4-near-pull "$N" a_near_pair_out_of_range_is_refused_by_name 'pull.checked_scale(second_mass)?,' 'pull * second_mass,'
mut K5-new-velocity "$N" "$kick" 'bodies[i].velocity.checked_add(a.checked_scale(dt)?)' 'Some(bodies[i].velocity + a.checked_scale(dt)?)'
mut K6-change "$N" "$kick" 'bodies[i].velocity.checked_add(a.checked_scale(dt)?)' 'bodies[i].velocity.checked_add(*a * dt)'
mut K7-mass "$N" "$kick" '.map(|&i| Fix128::ONE.checked_div(bodies[i].inv_mass))' '.map(|&i| Some(Fix128::ONE / bodies[i].inv_mass))'
mut E1-energy "$N" "$ends" 'acc.checked_add(m.checked_mul(v.checked_length_squared()?)?.half())' 'Some(acc + m.checked_mul(v.checked_length_squared()?)?.half())'
mut E2-momentum "$N" "$ends" 'acc.checked_add(v.checked_scale(m)?)' 'Some(acc + v.checked_scale(m)?)'
mut V1-kept-cache "$N" "$verlet" 'self.cached_law = None;' ''
mut V2-writes-before-the-last-pull "$N" "$verlet" 'law.accelerations(&moved, masses, &mut self.acc)?;' 'positions.copy_from_slice(&moved); law.accelerations(&moved, masses, &mut self.acc)?;'
mut V3-position "$N" "$verlet" 'x.checked_add(v.checked_scale(dt)?)?' '(*x + v * dt)'

echo "ran $ran, fail $fail"
[ "$ran" = 16 ] && [ "$fail" = 0 ]
