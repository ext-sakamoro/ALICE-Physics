"""Plants one fault after the other in the library and runs the tests that have to see it."""
import re
import subprocess
import sys

SOLVER, GROUPS = "src/solver.rs", "src/solver/speed_groups.rs"
BARS = ["--release", "--test", "analytic_speed_pass_balls"]
LIB = ["--lib"]
# what is wrong, [(file, text, its replacement)], cargo arguments, test filter,
# tests that have to fail, tests that stay green
FAULTS = [
    (
        "the arm turns with the ball again",
        [(SOLVER, "        if ball {\n            return (anchor.r_a", "        if ball && i == usize::MAX {\n            return (anchor.r_a")],
        BARS,
        "a_ball_that",
        ["a_ball_that_lands_aslant_loses_what_friction_can_take"],
        [],
    ),
    (
        "the approach speed alone is read with the turned arm",
        [(SOLVER, "self.speed_arms(i, group.is_some());\n            let relative =", "self.speed_arms(i, group.is_none() && false);\n            let relative =")],
        BARS,
        "a_ball_that",
        ["a_ball_that_spins_lands_like_one_whose_contact_point_slips"],
        ["a_ball_that_lands_aslant_loses_what_friction_can_take"],
    ),
    (
        "a body without a radius counts as a ball",
        [(SOLVER, "                .is_some_and(Option::is_some)\n                && self.body_colliders", "                .is_some()\n                && self.body_colliders")],
        LIB,
        "only_a_body_with_nothing_but_its_radius_is_a_ball",
        ["only_a_body_with_nothing_but_its_radius_is_a_ball"],
        [],
    ),
    (
        "a body with a distance field counts as a ball",
        [(SOLVER, "                && !carries[*i]\n", "                && (carries[*i] || !carries[*i])\n")],
        LIB,
        "only_a_body_with_nothing_but_its_radius_is_a_ball",
        ["only_a_body_with_nothing_but_its_radius_is_a_ball"],
        [],
    ),
    (
        "the groups come from one sweep over the contacts",
        [
            (GROUPS, "(root(&mut parent, a), root(&mut parent, b))", "(parent[a], parent[b])"),
            (GROUPS, ".map(|i| root(&mut parent, i))", ".map(|i| parent[i])"),
        ],
        LIB,
        "speed_groups",
        ["the_groups_do_not_depend_on_the_order_of_insertion"],
        [],
    ),
    (
        "nothing is taken back",
        [
            (SOLVER, 'if rule.takes_back {', 'if rule.takes_back && inv_dt.is_zero() {'),
        ],
        BARS,
        "a_heavy_ball",
        ['a_heavy_ball_on_a_light_one_stays_down_without_a_rebound', 'a_heavy_ball_on_a_light_one_comes_back_slowly_with_the_default_rebound'],
        [],
    ),
    (
        "a contact may pull",
        [
            (SOLVER, '-(c.cached_lambda * inv_dt)', '-(c.cached_lambda * inv_dt) - Fix128::from_int(1_000_000)'),
        ],
        BARS,
        "a_heavy_ball_on_a_light_one_stays_down_without_a_rebound",
        ['a_heavy_ball_on_a_light_one_stays_down_without_a_rebound'],
        [],
    ),
    (
        "a group that bounces gets all passes too",
        [
            (GROUPS, 'Some(g) if !bounced[*g] =>', 'Some(g) if *g < bounced.len() =>'),
        ],
        BARS,
        "a_",
        ['a_heavy_ball_on_a_light_one_comes_back_slowly_with_the_default_rebound', 'a_hit_on_two_balls_against_the_engine_before', 'a_column_hit_from_above_against_the_engine_before'],
        [],
    ),
    (
        "one pass for every group",
        [
            (GROUPS, 'iterations.max(SPEED_PASSES)', 'iterations'),
        ],
        BARS,
        "a_heavy_ball",
        ['a_heavy_ball_on_a_light_one_stays_down_without_a_rebound', 'a_heavy_ball_on_a_light_one_comes_back_slowly_with_the_default_rebound'],
        [],
    ),
    (
        "only the contact that bounces is left out",
        [
            (GROUPS, 'Some(g) if !bounced[*g] =>', 'Some(g) if *g < bounced.len() && !hit =>'),
        ],
        BARS,
        "a_column_hit_from_above_against_the_engine_before",
        ['a_column_hit_from_above_against_the_engine_before'],
        [],
    ),
    (
        "the friction's cap leaves out the speed pass",
        [
            (SOLVER, 'constraint.friction * (constraint.cached_lambda * inv_dt + accumulated[i]);', 'constraint.friction * (constraint.cached_lambda * inv_dt);'),
        ],
        BARS,
        "a_ball_that",
        ['a_ball_that_lands_aslant_loses_what_friction_can_take'],
        [],
    ),
    (
        "a ball that leaves both surfaces keeps the push",
        [
            (SOLVER, 'if lowest.is_some() && d[..len]', 'if lowest.is_some() && len == 0 && d[..len]'),
        ],
        LIB,
        "a_ball_that_leaves_both_surfaces_gives_back_the_whole_push",
        ['a_ball_that_leaves_both_surfaces_gives_back_the_whole_push'],
        [],
    ),
]


def main() -> int:
    missed = 0
    for what, edits, arguments, chosen, fail, stay in FAULTS:
        kept = {}
        for path, text, wrong in edits:
            source = open(path, encoding="utf-8").read()
            kept.setdefault(path, source)
            if source.count(text) != 1:
                print(f"FAULT {what}: its place is found {source.count(text)} times")
                return 2
            open(path, "w", encoding="utf-8").write(source.replace(text, wrong))
        run = subprocess.run(
            ["cargo", "test", *arguments, "--", "--nocapture", "--test-threads=1", chosen],
            capture_output=True,
            text=True,
        )
        for path, source in kept.items():
            open(path, "w", encoding="utf-8").write(source)
        out = run.stdout + run.stderr
        failed = {name.split("::")[-1] for name in re.findall(r"^    (\S+)$", out, re.M)}
        ran = sum(int(n) + int(m) for n, m in re.findall(r"(\d+) passed; (\d+) failed", out))
        seen = ran > 0 and all(name in failed for name in fail)
        seen = seen and not any(name in failed for name in stay)
        missed += not seen
        print(f"FAULT {what}: {'seen' if seen else 'MISSED'}, {ran} tests ran, failed {sorted(failed)}")
        for line in out.splitlines():
            if "BAR " in line or line.startswith("error"):
                print("   ", line)
    print(f"{len(FAULTS)} faults, {missed} missed")
    return 1 if missed else 0


sys.exit(main())
