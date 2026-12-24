#!/usr/bin/env bash
# One mutation of the friction between the particle fluid and its solids (src/fluid.rs), each
# run through scripts/mutant_probe.py against the test of src/fluid.rs (friction_tests) it
# must turn red (filter = the exact test name, with a base run first). Prints one line per
# mutation, `MUT|<name>|<test>|exit=<code>|<verdict>|<probe line>`, and exits 0 only when every
# one is KILLED. Run from the repository root on a clean tree:
#
#   bash scripts/fluid_friction_mutants.sh
#
# Author: Moroya Sakamoto
set -u
cd "$(dirname "$0")/.." || exit 9
if [ -n "$(git status --porcelain -- src/fluid.rs src/fluid_boundary_map.rs)" ]; then
    echo "refusing: a file this script mutates or runs has uncommitted changes" >&2
    exit 9
fi

verdict() {
    case "$1" in
        0) echo KILLED ;; 2) echo SURVIVED ;; 3) echo UNVIABLE ;; 4) echo NOTHING ;;
        5) echo BAD_MUTATION ;; 6) echo BASE_FAILED ;; 7) echo NOT_RESTORED ;; 8) echo KILLED_BY_OTHER_PANIC ;; *) echo "EXIT_$1" ;;
    esac
}
fail=0
probe() { # name file test from to [the oracle's own panic text, which the kill must carry]
    local expect=()
    [ -n "${6:-}" ] && expect=(--expect "$6")
    python3 scripts/mutant_probe.py --file "$2" --from "$4" --to "$5" --base ${expect[@]+"${expect[@]}"} \
        -- --locked --profile ci-test --lib "fluid::friction_tests::$3" -- --exact > "/tmp/mut-$1.log" 2>&1
    local rc=$?
    echo "MUT|$1|fluid::friction_tests::$3|exit=$rc|$(verdict "$rc")|$(cat "/tmp/mut-$1.log")"
    [ "$rc" = 0 ] || fail=1
}
F=src/fluid.rs
REFUSED=a_negative_coefficient_is_refused_by_value_and_a_solid_keeps_its_own
SLIDE=a_sliding_point_loses_mu_g_dt_and_the_ground_receives_it
STOP=a_point_slower_than_the_bound_stops_and_does_not_turn_round
BELT=a_moving_solid_drags_a_point_at_rest_along
PULL=a_solid_that_pulls_gives_no_friction

probe A1_negative_taken "$F" "$REFUSED" '        if mu < Fix128::ZERO {
            return Err(NegativeFriction(mu));' '        if mu < Fix128::from_int(-1) {
            return Err(NegativeFriction(mu));'
probe A2_text "$F" "$REFUSED" '"a friction coefficient of {} is negative"' '"a friction coefficient of {} is refused"'
probe A3_not_stored src/fluid_boundary_map.rs "$REFUSED" '        self.friction = friction;' '        let _ = friction;'
probe V1_position_left "$F" "$SLIDE" '                self.positions[i] = x + shift;' '                self.positions[i] = x;'
probe V2_velocity_left "$F" "$SLIDE" '                self.velocities[i] = v;
                moved = true;
            }
            self.boundary' '                moved = true;
            }
            self.boundary'
probe V3_mu_doubled "$F" "$SLIDE" '                let bound = mu * push;' '                let bound = mu * push * Fix128::from_int(2);'
probe V4_clamp_removed "$F" "$STOP" '                let dv = if bound >= speed {' '                let dv = if bound < Fix128::ZERO {'
probe V5_solid_velocity_ignored "$F" "$BELT" 'self.velocities[i] - self.bodies[k].surface_velocity(x);' 'self.velocities[i];'
probe V6_surface_velocity_zero src/fluid_boundary_map.rs "$BELT" '.map_or(Vec3Fix::ZERO, |f| f.point_velocity(p))' '.map_or(Vec3Fix::ZERO, |f| f.point_velocity(p) * Fix128::ZERO)'
probe V7_pull_taken_as_push "$F" "$PULL" '                if push <= Fix128::ZERO {
                    continue;
                }
                self.body_frictions' '                self.body_frictions'
probe L1_no_reaction "$F" "$SLIDE" '                *f = *f - on_fluid;
            }
        }
        moved' '                *f = *f - Vec3Fix::ZERO;
            }
        }
        moved'
probe L2_no_torque "$F" "$SLIDE" '                    *l = *l - (x - origin).cross(given);' '                    *l = *l - (x - origin).cross(Vec3Fix::ZERO);'
probe L3_impulse_not_reported "$F" "$SLIDE" 'self.body_frictions[k].impulse - given;' 'self.body_frictions[k].impulse;'
probe L4_push_not_reported "$F" "$SLIDE" 'self.body_frictions[k].push + push * m;' 'self.body_frictions[k].push;'
probe W1_call_removed "$F" "$SLIDE" '            if self.apply_body_friction(dt, inv_dt) {' '            if dt < Fix128::ZERO && self.apply_body_friction(dt, inv_dt) {'

exit "$fail"
