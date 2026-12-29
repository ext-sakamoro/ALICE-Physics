#!/usr/bin/env bash
# Mutation check of the far ray queries: each scaled length and each step of the scaled call,
# broken one at a time, must turn a test of tests/analytic_far_shape_raycast.rs red.
#
#   MUT|<name>|<test>|exit=<code>|<KILLED|...>|<detail>
#
# Exits 0 only when every mutation named here ran and is KILLED. Run from the repository root on
# a clean tree:
#
#   bash scripts/far_shape_ray_mutants.sh
set -uo pipefail
if [ -n "$(git status --porcelain -- src tests)" ]; then
    echo "error: src or tests has changes" >&2
    exit 2
fi
S=src/shape_raycast.rs
logs=$(mktemp -d)
fail=0
ran=0
mut() { # name test from to
    python3 scripts/mutant_probe.py --file "$S" --from="$3" --to="$4" --base \
        -- --locked --profile ci-test --test analytic_far_shape_raycast "$2" -- --exact \
        > "$logs/$1.log" 2>&1
    local code=$? last word
    last=$(tail -1 "$logs/$1.log")
    case "$code" in
        0) word=KILLED ;;
        2) case "$last" in *'PROBE|survived'*) word=SURVIVED ;; *) word=NOT_RUN ;; esac ;;
        3) word=UNVIABLE ;;
        8) word=KILLED_BY_OTHER_PANIC ;;
        *) word="EXIT_$code" ;;
    esac
    echo "MUT|$1|$2|exit=$code|$word|$last"
    ran=$((ran + 1))
    [ "$code" = 0 ] || fail=1
}
CYL=a_far_cylinder_is_met_where_its_closed_form_says
CONE=a_far_cone_is_met_where_its_closed_form_says
WEDGE=a_far_wedge_is_met_where_its_closed_form_says
BALL=far_sphere_children_are_met_where_their_closed_form_says
CAPS=far_capsule_children_are_met_where_their_closed_form_says
BOX=far_box_children_are_met_where_their_closed_form_says
HULL=far_hull_children_are_met_where_their_closed_form_says
ALL=all_hits_and_any_hit_agree_with_the_closed_form_far_away

mut A1_cylinder_radius "$CYL" '} => Shape::Cylinder {
            radius: radius.shr_bits(k),' '} => Shape::Cylinder {
            radius,'
mut A2_cylinder_half_height "$CYL" '} => Shape::Cylinder {
            radius: radius.shr_bits(k),
            half_height: half_height.shr_bits(k),' '} => Shape::Cylinder {
            radius: radius.shr_bits(k),
            half_height,'
mut B1_cone_radius "$CONE" '} => Shape::Cone {
            radius: radius.shr_bits(k),' '} => Shape::Cone {
            radius,'
mut B2_cone_half_height "$CONE" '} => Shape::Cone {
            radius: radius.shr_bits(k),
            half_height: half_height.shr_bits(k),' '} => Shape::Cone {
            radius: radius.shr_bits(k),
            half_height,'
mut C1_wedge_width "$WEDGE" 'width: width.shr_bits(k),' 'width,'
mut C2_wedge_height "$WEDGE" 'height: height.shr_bits(k),
            depth' 'height,
            depth'
mut C3_wedge_depth "$WEDGE" 'depth: depth.shr_bits(k),' 'depth,'
mut D1_ball_radius "$BALL" 'radius: s.radius.shr_bits(k),' 'radius: s.radius,'
mut D2_ball_centre "$BALL" 'center: shrink(s.center, k),' 'center: s.center,'
mut E1_capsule_radius "$CAPS" 'c.radius.shr_bits(k),' 'c.radius,'
mut E2_capsule_lower_end "$CAPS" 'shrink(c.a, k),' 'c.a,'
mut E3_capsule_upper_end "$CAPS" 'shrink(c.b, k),' 'c.b,'
mut F1_box_centre "$BOX" 'center: shrink(b.center, k),' 'center: b.center,'
mut F2_box_half_x "$BOX" 'half_extents: shrink(b.half_extents, k),' 'half_extents: Vec3Fix::new(b.half_extents.x, b.half_extents.y.shr_bits(k), b.half_extents.z.shr_bits(k)),'
mut F3_box_half_y "$BOX" 'half_extents: shrink(b.half_extents, k),' 'half_extents: Vec3Fix::new(b.half_extents.x.shr_bits(k), b.half_extents.y, b.half_extents.z.shr_bits(k)),'
mut F4_box_half_z "$BOX" 'half_extents: shrink(b.half_extents, k),' 'half_extents: Vec3Fix::new(b.half_extents.x.shr_bits(k), b.half_extents.y.shr_bits(k), b.half_extents.z),'
mut G1_hull_corners "$HULL" 'map(|&v| shrink(v, k))' 'copied()'
mut H1_ball_place "$BALL" 'local_position: shrink(child.local_position, k),' 'local_position: child.local_position,'
mut H2_ball_turn "$BALL" 'local_rotation: child.local_rotation,' 'local_rotation: QuatFix::IDENTITY,'
mut H3_capsule_turn "$CAPS" 'local_rotation: child.local_rotation,' 'local_rotation: QuatFix::IDENTITY,'
mut H4_box_turn "$BOX" 'local_rotation: child.local_rotation,' 'local_rotation: QuatFix::IDENTITY,'
mut H5_hull_turn "$HULL" 'local_rotation: child.local_rotation,' 'local_rotation: QuatFix::IDENTITY,'
mut I1_distance_not_shifted_back "$CYL" '            // t ≤ m = floor(max_t / 2ᵏ), so t · 2ᵏ ≤ max_t fits
            hit.map(|h| LocalHit {
                t: shl_bits(h.t, k),' '            // t ≤ m = floor(max_t / 2ᵏ), so t · 2ᵏ ≤ max_t fits
            hit.map(|h| LocalHit {
                t: h.t,'
mut I2_reach_not_shifted "$CYL" 'max_t.shr_bits(k),
        );' 'max_t,
        );'
mut I3_advance_not_added "$CYL" 'self.body_hit_scaled(radius, collider, body, origin, dir, max_t, k)
            };
            return hit.map(|h| LocalHit {
                t: t0 + h.t,' 'self.body_hit_scaled(radius, collider, body, origin, dir, max_t, k)
            };
            return hit.map(|h| LocalHit {
                t: h.t,'
mut I4_always_unscaled "$CONE" 'let k = body_scale_bits(extent).max(shape_scale_bits(collider));
            let hit = if k == 0 {' 'let k = body_scale_bits(extent).max(shape_scale_bits(collider));
            let hit = if k < 64 {'
mut I5_all_not_shifted_back "$ALL" '            // t ≤ m = floor(max_t / 2ᵏ), so t · 2ᵏ ≤ max_t fits
            hit.map(|h| LocalHit {
                t: shl_bits(h.t, k),' '            // t ≤ m = floor(max_t / 2ᵏ), so t · 2ᵏ ≤ max_t fits
            hit.map(|h| LocalHit {
                t: h.t,'

named=$(grep -cE '^mut [A-Z][0-9]+_' "scripts/$(basename "$0")")
[ "$named" -gt 0 ] || { echo "error: no mutation is named" >&2; fail=1; }
[ "$ran" = "$named" ] || { echo "error: $ran of $named mutations ran" >&2; fail=1; }
echo "mutations run: $ran of $named, logs in $logs"
exit $fail
