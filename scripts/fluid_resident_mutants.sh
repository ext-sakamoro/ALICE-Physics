#!/usr/bin/env bash
# One mutation of the water resident (src/fluid_participant.rs), of the step's impulse sums
# in the fluid (src/fluid.rs) and of the world's stable-id lookup
# (src/world_participant.rs), each run through scripts/mutant_probe.py against the test it
# must turn red (filter = the exact test name, with a base run first). Prints one line per
# mutation:
#
#   MUT|<name>|<test>|exit=<code>|<KILLED|SURVIVED|UNVIABLE|NOTHING|BAD_MUTATION|BASE_FAILED|NOT_RESTORED|KILLED_BY_OTHER_PANIC>|<probe line>
#
# and exits 0 only when every mutation is KILLED. Run from the repository root on a clean
# tree (the probe restores each file from its own copy):
#
#   bash scripts/fluid_resident_mutants.sh
#
# Author: Moroya Sakamoto
set -u
cd "$(dirname "$0")/.." || exit 9
if [ -n "$(git status --porcelain -- src/fluid.rs src/fluid_participant.rs src/world_participant.rs tests/analytic_fluid_resident.rs)" ]; then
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
        -- --locked --profile ci-test --test analytic_fluid_resident "$3" -- --exact > "/tmp/mut-$1.log" 2>&1
    local rc=$?
    echo "MUT|$1|analytic_fluid_resident::$3|exit=$rc|$(verdict "$rc")|$(cat "/tmp/mut-$1.log")"
    [ "$rc" = 0 ] || fail=1
}
R=src/fluid_participant.rs
F=src/fluid.rs
PARITY=a_static_coupled_solid_steps_as_with_sdf_body_bit_for_bit
DAMP=the_frame_damping_does_not_depend_on_the_world_substep_count
LEDGER=the_momentum_ledger_closes_over_a_dropped_body_without_damping
TERMS=the_momentum_ledger_carries_damping_and_vorticity
RENUMBER=a_coupled_body_keeps_its_coupling_when_another_body_is_removed

# (f) the last fluid substep's force is staged instead of the impulse over h divided by h
probe F1_last_substep_force "$R" "$LEDGER" '            ctx.add_force(i, j * inv_h)' \
    '            ctx.add_force(i, self.fluid.body_forces()[k])'
# the body is not pushed at all
probe F2_force_not_staged "$R" "$LEDGER" '            ctx.add_force(i, j * inv_h)' '            ctx.add_force(i, Vec3Fix::ZERO)'
# the fluid keeps only the last substep's impulse
probe F3_impulse_last_substep "$F" "$LEDGER" \
    '            self.body_impulses[k] = self.body_impulses[k] + self.body_forces[k] * dt;' \
    '            self.body_impulses[k] = self.body_forces[k] * dt;'
# the walls' impulse keeps only the last wall particle
probe F4_wall_impulse_last "$F" "$LEDGER" '            self.wall_impulse = self.wall_impulse + *f * dt;' \
    '            self.wall_impulse = *f * dt;'
# (g) the retention per frame applied once per world substep
probe G1_damping_per_world_substep "$R" "$DAMP" '            let factor = if h == self.frame {' \
    '            let factor = if true {'
# the frame damping not applied
probe G2_damping_dropped "$R" "$PARITY" '                *v = *v * factor;' '                let _ = factor;'
# (h) vorticity confinement left out of the ledger
probe H1_vorticity_not_a_term "$R" "$TERMS" '            vorticity: stages.vorticity * m,' \
    '            vorticity: Vec3Fix::ZERO,'
# the damping term left out of the ledger
probe H2_damping_not_a_term "$R" "$TERMS" '            damping: (after - stepped) * m,' \
    '            damping: Vec3Fix::ZERO,'
# the coupled body found by its id read as an index (true only until a body is removed)
probe I1_id_as_index "$R" "$RENUMBER" '                ctx.body_index_of(id)' \
    '                usize::try_from(id).ok().filter(|&i| i < ctx.bodies().len())'
# the world passes no stable ids to its participants
probe I2_ids_not_passed src/world_participant.rs "$RENUMBER" \
    '                    .with_body_stable_ids(world.stable_ids);' \
    '                    .with_body_stable_ids(&[]);'

# (i) the contact normal of a turned body read in the world frame (not turned by its rotation)
probe I3_contact_normal_world_frame "$F" a_turned_static_solid_keeps_the_water_out \
    '    let normal = frame.to_world(sdf.local_normal_to_world(nx, ny, nz));' \
    '    let normal = sdf.local_normal_to_world(nx, ny, nz);'

# the torque on a coupled body left out
ANGULAR=angular_momentum_about_the_origin_is_kept_with_a_turned_off_centre_body
probe T1_torque_zeroed "$R" "$ANGULAR" '            ctx.add_torque(i, l * inv_h)' '            ctx.add_torque(i, Vec3Fix::ZERO)' \
    "angular momentum residual over its bound"
# the torque taken about the world origin instead of the body's centre
probe T2_arm_about_origin "$F" "$ANGULAR" '                    torque = torque + (*x - origin).cross(f);' \
    '                    torque = torque + (*x).cross(f);' \
    "angular momentum residual over its bound"

# the density corrections' torque with the particles after the substep (x_{k+1}, here the
# predicted positions) instead of where the substep started
probe A1_density_arm_after_substep "$F" "$ANGULAR" \
    '            for (i, x) in self.positions.iter().enumerate() {' \
    '            for (i, x) in self.predicted.iter().enumerate() {' \
    "angular momentum residual over its bound"

# the contact push's arm before vs after its projection is not a mutant: the projection's
# move and the velocity change are both along the contact normal, so their cross product is 0
# the projection's jump left out of the ledger
probe A3_jump_not_a_term "$R" "$ANGULAR" '            contact_jump: self.fluid.contact_jump(),' \
    '            contact_jump: Vec3Fix::ZERO,' \
    "angular momentum residual over its bound"

# no buoyancy: the body is not pushed by the water (oracle 11)
probe F5_no_buoyancy "$R" a_box_floats_at_the_archimedes_height '            ctx.add_force(i, j * inv_h)' \
    '            ctx.add_force(i, Vec3Fix::ZERO)'

# the water's own pair term left out of the ledger
probe A4_pair_term_not_a_term "$R" "$ANGULAR" '            pair_angular: self.fluid.pair_angular(),' \
    '            pair_angular: Vec3Fix::ZERO,' \
    "angular momentum residual over its bound"

# the contact push not credited to the body's angular impulse
probe A5_contact_torque_dropped "$F" "$ANGULAR" \
    '                            *l = *l - (self.positions[i] - origin).cross(dv * m);' \
    '                            *l = *l - Vec3Fix::ZERO;' \
    "angular momentum residual over its bound"
# the torque dropped while the ledger's impulse to the bodies is inflated a trillionfold: the
# bound is scaled from the body's state, so the inflated term must not widen it
probe A6_torque_dropped_to_bodies_inflated "$R" "$ANGULAR" '            ctx.add_torque(i, l * inv_h)' \
    '            { to_bodies = to_bodies * Fix128::from_int(1_000_000_000_000); } ctx.add_torque(i, Vec3Fix::ZERO)' \
    "angular momentum residual over its bound"

exit "$fail"
