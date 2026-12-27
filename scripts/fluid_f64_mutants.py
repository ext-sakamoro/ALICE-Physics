#!/usr/bin/env python3
"""Hand-written mutants of the fluid in doubles (src/fluid_f64.rs), each against its three groups of tests. Not a gate:
run by hand, on a clean tree, from the root of the repository.

fluid_f64_mutants.py list     checks that every edit fits exactly once
fluid_f64_mutants.py run I N  runs shard I of N; exits 0 only when every mutant turns the tests named for it red

A red test counts by the comparison that failed in it: an `assert`, or a refusal that was asked for and did not come
(the message then ends in `Ok(())`). The scenes' own `assert` that a body is still over the floor they were made for
(BEYOND) compares nothing with an expected value, so it counts as a stop. A mutant that is only stopped has to stand in
ONLY_STOPPED with the message each stop must carry; any other one without a failed comparison is an error.

Author: Moroya Sakamoto
"""
import pathlib
import re
import subprocess
import sys

SOURCE = pathlib.Path("src/fluid_f64.rs")
A = {
    "a": "momentum_changes_by_the_weight_and_by_what_the_floor_gave",
    "b": "every_pair_within_the_kernel_is_used",
    "e": "one_step_from_the_same_state_agrees_with_the_step_in_fixed_point",
    "fall": "particles_apart_from_each_other_fall_freely",
    "lattice": "the_rest_lattice_reads_the_rest_density",
    "drop": "a_single_drop_is_pushed_out_of_the_floor_as_the_multiplier_says",
    "cube": "eight_particles_pressed_together_part_as_one_number_says",
    "weight": "at_rest_the_floor_carries_the_weight",
    "far": "a_step_far_beyond_all_usual_sizes_is_as_the_equations_say",
    "deep": "deep_in_the_floor_the_density_stays",
    "c": "the_ends_have_the_pinned_bits",
}
MADE = "a_body_made_beyond_the_limit_of_a_place_is_refused"
TAKEN = "a_body_taken_over_beyond_the_limit_of_a_place_is_refused"
LOADED = "a_stored_state_beyond_the_limit_of_a_place_is_refused"
STOPPED = "a_body_that_the_floor_stops_out_of_all_numbers_is_refused"
LIMIT = "a_place_is_taken_up_to_its_limit_and_refused_beyond"
LEAVE = "a_step_that_would_leave_the_finite_numbers_is_refused"
NAMES = "what_this_law_does_not_take_is_refused_by_name"
NO_NUMBER = "a_floor_that_answers_no_number_is_refused"
MORE = "a_fluid_with_more_than_a_level_floor_is_not_taken_over"
DEPTH = "a_beginning_under_the_floor_is_taken_down_to_a_millionth_of_a_metre"
CHANGE = "another_step_and_numbers_that_are_none_are_refused_and_change_nothing"
STATE = "a_state_of_another_law_is_refused_by_name"
OVER = "a_run_goes_over_from_the_law_in_fixed_point"
COLUMN = "the_column_has_the_stored_nodes_of_the_map"
NONE = "a_number_that_is_none_does_not_pass_a_step"
HIGH = "a_floor_too_high_for_its_own_field_is_refused"
FLOOR = "a_floor_wrong_in_one_place_or_one_part_is_refused"
ENDS = "the_first_and_the_last_particle_are_asked_too"
GOES_ON = "a_stored_state_goes_on_with_the_same_bits"

CHECK = """        for (particle, place) in room.p.iter().enumerate() {
            within(particle, place)?;
        }
"""
HEIGHTS = "(-REACH..=REACH).all(|k| {"
DOOR = "places.iter().zip(speeds).enumerate()"
ENTER_LOAD = "        enter(&x, &v, self.law.height)?;\n"
ENTER_TAKE = "        enter(&x, &v, law.height)?;\n"
ENTER_NEW = "        enter(places, speeds, law.height)?;\n"
HEAD = "        let mut pairs = [0; PASSES + 1];\n"
REFUSE = """        if !places.is_empty() {
            return Err(FluidF64Refusal::Unsupported(FluidF64Unsupported::NotLevel));
        }
"""
IDLE = "        // everything up to the end works in the room; the state is written once, at the end\n"
BONDS = "        pairs[PASSES] = room.bonds(law);\n"
WRITTEN = "        core::mem::swap(&mut self.v, &mut room.u);\n"
GIVEN = "        self.given = pushed * PER_DT * law.mass + stopped * law.mass;\n"
PAIR = "let k = own + self.lambda[j];"
# name, [(old text, new text)], the tests that have to go red
FAULTS = [
    ("a new body without its check", [(ENTER_NEW, "")], [MADE]),
    ("a body taken over without its check", [(ENTER_TAKE, "")], [TAKEN]),
    ("a stored state without its check", [(ENTER_LOAD, "")], [LOADED, STATE]),
    ("the check behind the floor's stop", [(CHECK, ""), (BONDS, CHECK + BONDS)], [STOPPED, LIMIT]),
    ("the state written before the check", [(CHECK, "        self.x.copy_from_slice(&room.p);\n" + CHECK)], [LIMIT, LEAVE, NONE]),
    ("the speeds written before the check", [(CHECK, "        self.v.copy_from_slice(&room.u);\n" + CHECK)], [LIMIT, LEAVE, NONE]),
    ("no check of a step", [(CHECK, "")], [LIMIT, LEAVE, STOPPED, NONE]),
    ("a density that is no number read as none", [("let over = if over < 0.0 { 0.0 } else { over };", "let over = if over > 0.0 { over } else { 0.0 };")], [NONE]),
    ("depth not asked", [("if value > DEEPEST {", "if value > 1.0 {")], [DEPTH, STATE]),
    ("the floor asked over the middle only", [("const ASIDE: i64 = 5;", "const ASIDE: i64 = 0;")], [FLOOR]),
    ("the floor not asked at +x", [("(ASIDE, 0), ", "")], [FLOOR]),
    ("the floor not asked at -x", [("(-ASIDE, 0), ", "")], [FLOOR]),
    ("the floor not asked at +z", [("(0, ASIDE), ", "")], [FLOOR]),
    ("the floor not asked at -z", [(", (0, -ASIDE)]", "]")], [FLOOR]),
    ("only the first axis asked for a period", [("of.periodic.iter().any(Option::is_some)", "of.periodic[0].is_some()")], [NAMES]),
    ("a solid's own frame not asked", [("if solid.frame().is_some() {", "if false {")], [MORE]),
    ("beside the middle only the surface asked", [(HEIGHTS, HEIGHTS.replace(".all", ".filter(|k| (x == 0 && z == 0) || *k == 0).all"))], [FLOOR]),
    ("beside the middle nothing asked near the top", [(HEIGHTS, HEIGHTS.replace(".all", ".filter(|k| (x == 0 && z == 0) || *k < 6).all"))], [FLOOR]),
    ("beside the middle nothing asked near the bottom", [(HEIGHTS, HEIGHTS.replace(".all", ".filter(|k| (x == 0 && z == 0) || *k > -6).all"))], [FLOOR]),
    ("a floor that is higher not refused", [("(distance - over.to_f64()).abs() <= within", "(distance - over.to_f64()) <= within")], [FLOOR]),
    ("a floor that is lower not refused", [("(distance - over.to_f64()).abs() <= within", "(over.to_f64() - distance) <= within")], [FLOOR]),
    ("the normal's part along x not asked", [("                    && n.x.to_f64().abs() <= upright\n", "")], [FLOOR]),
    ("the normal's part along z not asked", [("                    && n.z.to_f64().abs() <= upright\n", "")], [FLOOR]),
    ("the normal's part upright not asked", [("                    && (n.y.to_f64() - 1.0).abs() <= upright\n", "")], [FLOOR]),
    ("the first particle not asked at the door", [(DOOR, DOOR + ".skip(1)")], [ENDS]),
    ("the last particle not asked at the door", [(DOOR, DOOR + ".take(places.len().saturating_sub(1))")], [ENDS]),
    ("the first particle not asked in a step", [(CHECK, CHECK.replace("enumerate()", "enumerate().skip(1)"))], [ENDS]),
    ("the last particle not asked in a step", [(CHECK, CHECK.replace("enumerate()", "enumerate().take(room.p.len().saturating_sub(1))"))], [ENDS]),
    ("the normal not asked for a number", [("if !(a.is_finite() && b.is_finite() && c.is_finite()) {", "if false {")], [NO_NUMBER]),
    ("friction not asked", [("if !solid.friction().value().is_zero() {", "if false {")], [MORE]),
    ("a change of the speeds not asked", [("if !v.iter().zip(by).all(|(v, by)| (v + by).is_finite()) {", "if false {")], [CHANGE, LEAVE]),
    ("a step of any length", [("if dt != Fix128::from_ratio(1, 60) {", "if dt.is_zero() {")], [CHANGE]),
    ("the height left out of the floor", [("lowest: (height - step", "lowest: (Fix128::ZERO - step")], [OVER]),
    ("the height left out of the stop", [("if p[1] < law.height {", "if p[1] < 0.0 {"), ("p[1] = law.height;", "p[1] = 0.0;")], [DEPTH]),
    ("a pair's correction to one side only", [("                    let of = d[c] * k;\n                    a[c] += of;\n                    b[c] -= of;", "                    let of = d[c] * k;\n                    a[c] += of;\n                    b[c] -= if i == 0 { 0.0 } else { of };")], ["a", "e", "cube"]),
    ("a pair's bond to one side only", [("- d[c] * *k;\n                    a[c] += of;\n                    b[c] -= of;", "- d[c] * *k;\n                    a[c] += of;\n                    b[c] -= if i == 0 { 0.0 } else { of };")], ["a", "e", "cube"]),
    ("the floor's push not told", [("*given += floor;", "*given += floor * 0.999;")], ["a"]),
    ("the list's limit doubled", [("margin * margin * 0.25 * 0.98", "margin * margin * 0.98")], ["b"]),
    ("the list without its margin", [("reach_sq: (h + margin) * (h + margin)", "reach_sq: h * h")], ["b"]),
    ("a pass missing", [("iter_mut().take(PASSES)", "iter_mut().take(PASSES - 1)")], ["e", "b", "drop"]),
    ("one pass instead of four", [("iter_mut().take(PASSES)", "iter_mut().take(1)")], ["e", "b", "drop", "cube"]),
    ("viscosity left out", [("(other[c] - own[c]) * w - d[c]", "(other[c] - own[c]) * w * 0.0 - d[c]")], ["e", "cube"]),
    ("cohesion left out", [("- d[c] * *k;", "- d[c] * *k * 0.0;")], ["e", "cube"]),
    ("density kernel a millionth larger", [("let w = 315.0 /", "let w = 315.000315 /")], ["lattice", "drop", "cube", "e"]),
    ("slope a millionth larger", [("g: -45.0 /", "g: -45.000045 /")], ["e", "cube"]),
    ("the neighbours' density for one of a pair only", [("b[3] += *w;", "b[3] += *w * 0.0;")], ["lattice", "cube", "e"]),
    ("one multiplier of a pair", [(PAIR, "let k = own * 2.0;")], ["e"]),
    ("the multiplier of the partner left out", [(PAIR, "let k = own;")], ["e", "cube"]),
    ("multiplier a millionth larger", [("-over / (s + law.softening)", "-over * 1.000001 / (s + law.softening)")], ["drop", "cube", "e"]),
    ("softening left out", [("-over / (s + law.softening)", "-over / s")], ["cube", "e"]),
    ("weight a millionth larger", [("config.gravity.y.to_f64() * DT,", "config.gravity.y.to_f64() * DT * 1.000001,")], ["a", "fall", "e"]),
    ("the contact leaves the speed", [("                u[1] = 0.0;\n", "")], ["e"]),
    ("nothing below the lowest node", [("        let f = if f < 0.0 { 0.0 } else { f };\n", "        if f < 0.0 {\n            return [0.0; 2];\n        }\n")], ["far", "deep"]),
    ("the lowest node left out", [("if f < 0.0 { 0.0 } else { f };\n", "if f < 1.0 { 1.0 } else { f };\n")], ["far"]),
    ("the highest cell left out", [("if f >= (NODES - 1) as f64 {", "if f >= (NODES - 2) as f64 {")], ["e"]),
    ("the column one node too high", [("map.node(0, k, 0)", "map.node(0, k + 1, 0)")], [COLUMN, "e"]),
    ("the height left out of the column", [("    let lowest = height - step * Fix128::from_int(REACH);", "    let lowest = Fix128::ZERO - step * Fix128::from_int(REACH);")], [OVER]),
    ("the column not compared with a level floor's", [("if bits(nodes) != bits(level_column()?) {", "if false {")], [HIGH]),
    ("a stored state leaves the last step's numbers", [("        *self = Self::at(self.law.clone(), x, v);\n", "        self.x = x;\n        self.v = v;\n")], [GOES_ON]),
    ("the column from half a node lower, -8.5", [("    let lowest = height - step * Fix128::from_int(REACH);", "    let lowest = height - step * Fix128::from_ratio(17, 2);")], [COLUMN]),
    ("a fused multiply-add in the pair loop", [("                    let of = d[c] * k;\n                    a[c] += of;", "                    let of = d[c] * k;\n                    a[c] = d[c].mul_add(k, a[c]);")], ["c"]),
    # what the crate's constants add to an end, and constants off by parts of a trillion
    ("the known offset missing", [
        ("let mass = config.particle_mass.to_f64();", "let mass = config.particle_mass.to_f64() * (1.0 - 7.97612e-12);"),
        ("softening: softening.to_f64(),", "softening: softening.to_f64() * (1.0 - 1.595222e-11),"),
        ("[rho.to_f64(), grad.y.to_f64()];", "[rho.to_f64() * (1.0 + 7.986e-12), grad.y.to_f64()];"),
    ], ["lattice", "drop", "cube"]),
    ("mass a trillionth smaller", [("let mass = config.particle_mass.to_f64();", "let mass = config.particle_mass.to_f64() * (1.0 - 1e-12);")], ["lattice"]),
    ("softening a trillionth larger", [("softening: softening.to_f64(),", "softening: softening.to_f64() * (1.0 + 1e-12),")], ["drop"]),
    ("slope a hundred-billionth larger", [("g: -45.0 /", "g: -45.0 * (1.0 + 1e-11) /")], ["cube"]),
    ("the depth told too large by 5e-16 m", [("let value = height - place[1];", "let value = height - place[1] + 5e-16;")], [DEPTH]),
    # how small a fault of a constant is still seen: at 1e-14 the pinned bits alone, from 1e-13 on the closed forms too
    *[(f"{what} larger by {size}", [(old, new.replace("SIZE", size))], ["c", *(seen if size != "1e-14" else [])])
      for what, old, new, seen in (
          ("mass", "let mass = config.particle_mass.to_f64();", "let mass = config.particle_mass.to_f64() * (1.0 + SIZE);", ["lattice", "drop", "cube"]),
          ("softening", "softening: softening.to_f64(),", "softening: softening.to_f64() * (1.0 + SIZE),", ["drop"]))
      for size in ("1e-14", "1e-13", "1e-12")],
    # numbers that are none, written behind the step's own check: each test named has to count them, not pass over them
    ("a speed that is no number at the end of a step", [(WRITTEN, WRITTEN + "        if let Some(v) = self.v.first_mut() {\n            v[1] = f64::NAN;\n        }\n")], ["cube", OVER]),
    ("a push of the floor that is no number", [(GIVEN, GIVEN + "        self.given = f64::NAN;\n")], ["weight"]),
    ("two terms of the slope exchanged", [("(g[0] * g[0] + g[1] * g[1] + g[2] * g[2])", "(g[2] * g[2] + g[1] * g[1] + g[0] * g[0])")], ["c"]),
]
# a scene left its floor: a stop, not a comparison
BEYOND = "a centre beyond the floor of this test"
# the one mutant that no comparison catches: the tests it stops and their messages
ONLY_STOPPED = {
    "the height left out of the column": {
        DEPTH: "less than the limit under the floor: Unsupported(NotLevel)",
        OVER: "step 0, height in the field false: fluid in doubles: Unsupported(NotLevel)",
    },
}
OUTSIDE = (11 + 20, ["--test", "analytic_fluid_f64", "--test", "fluid_f64_state"])
# the tests inside the module take the whole crate's tests to build, so only the mutants they are meant for run them
INSIDE = (3, ["--lib", "fluid_f64::"])
# what is compared without a mutant: a scene that compares less proves nothing
COUNTS = {"E": 112, "LATTICE": 72, "DROP": 10, "CUBE": 6, "DEPTH": 1}


class Run:
    """The red tests of a run, how each was stopped, and what the oracles say they compared"""

    def __init__(self, inside):
        self.red, count, text = set(), 0, ""
        groups = [OUTSIDE, INSIDE] if inside else [OUTSIDE]
        for _, which in groups:
            done = subprocess.run(["cargo", "test", "--locked", "--release", "--no-fail-fast", *which, "--", "--show-output"],
                                  capture_output=True, text=True, encoding="utf-8", check=False)
            out = done.stdout + done.stderr
            text += out
            for name, verdict in re.findall(r"^test (?:fluid_f64::tests::)?(\w+) \.\.\. (ok|FAILED)$", out, re.MULTILINE):
                count += 1
                if verdict == "FAILED":
                    self.red.add(name)
        asked = sum(n for n, _ in groups)
        if count != asked:
            print(text[-6000:])
            sys.exit(f"{count} tests ran, not {asked}")
        # test, message, whether a comparison failed there; read while the mutant still stands in the source
        self.stops = {}
        for name, file, line, message in re.findall(
                r"^thread '([^']+)'.* panicked at (\S+?):(\d+):\d+:\n(.*)$", text, re.MULTILINE):
            at = pathlib.Path(file).read_text(encoding="utf-8").splitlines()[int(line) - 1]
            self.stops[name.split("::")[-1]] = (
                message, message != BEYOND
                and (bool(re.search(r"\bassert(_eq|_ne)?!", at)) or message.endswith("Ok(())")))
        self.outside = {}
        for what, count, out in re.findall(r"^JUDGED (\w+): (\d+) compared, .*?(\d+) outside$", text, re.MULTILINE):
            before = self.outside.get(what, (0, 0))
            self.outside[what] = (max(before[0], int(count)), before[1] + int(out))
        self.scenes = {m[1]: m[2] for m in re.finditer(r"^((?:DROP|CUBE) .*?, (?:place|speed)): .*(passed|red)$", text, re.MULTILINE)}


def replaced(text, changes, name):
    for old, new in changes:
        assert text.count(old) == 1, (name, old, text.count(old))
        text = text.replace(old, new)
    return text


def faulty(name, wanted, run):
    """What speaks against this mutant having been caught as it should"""
    bad = [f"{w} not red" for w in wanted if A.get(w, w) not in run.red]
    bad += [f"{test}: how it was stopped was not read" for test in sorted(run.red - run.stops.keys())]
    compared = [test for test in run.red if run.stops.get(test, ("", False))[1]]
    if name in ONLY_STOPPED:
        bad += [f"{test} without the message {message!r}" for test, message in ONLY_STOPPED[name].items()
                if run.stops.get(test, ("", False))[0] != message]
        if compared:
            bad.append(f"listed as only stopped, but compared in {sorted(compared)}")
    elif not compared:
        bad.append(f"no comparison failed: {run.stops}")
    for key, what in (("e", "E"), ("lattice", "LATTICE"), ("drop", "DROP"), ("cube", "CUBE")):
        if key in wanted and run.outside.get(what, (0, 0))[1] == 0:
            bad.append(f"{what} red without a number outside")
    if "is no number" in name:
        bad += [f"{w} red, but by no comparison" for w in wanted if A.get(w, w) not in compared]
    if "offset" in name:
        # the two scenes whose offset a wide bound would hide
        bad += [f"{scene} not red" for scene in ("DROP 6.8 m/s, place", "DROP 6.8 m/s, speed", "CUBE 0.001 m, place",
                                                 "CUBE 0.001 m, speed") if run.scenes.get(scene) != "red"]
    return bad


def main():
    if sys.argv[1:] != ["list"] and (len(sys.argv) != 4 or sys.argv[1] != "run"):
        sys.exit(__doc__)
    text = SOURCE.read_text(encoding="utf-8")
    # every mutant can be put in before any is tried: name, the text with the mutant, the tests that must be red
    mutants = [(name, replaced(text, changes, name), wanted) for name, changes, wanted in FAULTS]
    names = [name for name, *_ in mutants]
    assert len(set(names)) == len(names) and set(ONLY_STOPPED) <= set(names)
    if sys.argv[1] == "list":
        print(len(mutants), "mutants can be put in")
        return
    part, parts = int(sys.argv[2]), int(sys.argv[3])
    held = [str(SOURCE), "tests/analytic_fluid_f64.rs", "tests/fluid_f64_state.rs", "tests/fluid_f64"]
    if subprocess.run(["git", "status", "--porcelain", "--", *held], capture_output=True, text=True, check=True).stdout:
        sys.exit("refusing: a file this script changes or runs has uncommitted changes")
    try:
        shard(text, mutants, part, parts)
    finally:
        SOURCE.write_text(text, encoding="utf-8")


def shard(text, mutants, part, parts):
    known = Run(True)
    print("WITHOUT A MUTANT red:", sorted(known.red), "compared:", known.outside)
    if known.red or known.outside.keys() != COUNTS.keys() or any(
            known.outside[what] != (count, 0) for what, count in COUNTS.items()):
        sys.exit("without a mutant not all is compared, or not all is green")
    bad = []
    if part == 0:
        # the oracles have to need the type: all eleven red when it makes no body
        SOURCE.write_text(replaced(text, [(ENTER_NEW, ENTER_NEW + REFUSE)], "no type"), encoding="utf-8")
        red = Run(False).red
        blind = sorted(k for k in A if A[k] not in red)
        print("WITHOUT THE TYPE not red:", blind)
        rest = "        if !self.x.is_empty() {\n            return Ok(());\n        }\n"
        SOURCE.write_text(replaced(text, [(IDLE, IDLE + rest)], "no step"), encoding="utf-8")
        red = Run(False).red
        still = sorted(k for k in A if A[k] not in red)
        print("WITH A STEP THAT DOES NOTHING not red:", still)
        SOURCE.write_text(text, encoding="utf-8")
        bad += ["without the type"] * bool(blind) + ["with a step that does nothing"] * bool(still)
    tried = 0
    short = {v: k for k, v in A.items()}
    for n, (name, mutant, wanted) in enumerate(mutants):
        if n % parts != part:
            continue
        SOURCE.write_text(mutant, encoding="utf-8")
        run = Run(bool({COLUMN, NONE, HIGH} & set(wanted)))
        SOURCE.write_text(text, encoding="utf-8")
        tried += 1
        against = faulty(name, wanted, run)
        print(f"{'BAD' if against else 'KILLED'} {name}: red {sorted(short.get(r, r) for r in run.red)}", *against, sep="\n    ")
        for test, (message, compared) in sorted(run.stops.items()):
            print(f"    {'compared' if compared else 'stopped'} {short.get(test, test)}: {message}", flush=True)
        bad += [name] * bool(against)
    print("TRIED", tried, "of", len(mutants), "BAD:", bad)
    sys.exit(1 if bad or tried == 0 else 0)


if __name__ == "__main__":
    main()
