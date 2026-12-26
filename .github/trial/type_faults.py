"""Puts one fault at a time into the type and prints which tests go red. Usage: type_faults.py <part> <parts>"""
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
    ("softening left out", [("-over / (s + law.softening)", "-over / s")], ["drop", "cube", "e"]),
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
    # let through by the limits before the known offset was taken out of them, and by the allowances set by hand
    ("the known offset missing", [
        ("let mass = config.particle_mass.to_f64();", "let mass = config.particle_mass.to_f64() * (1.0 - 7.97612e-12);"),
        ("softening: softening.to_f64(),", "softening: softening.to_f64() * (1.0 - 1.595222e-11),"),
        ("[rho.to_f64(), grad.y.to_f64()];", "[rho.to_f64() * (1.0 + 7.986e-12), grad.y.to_f64()];"),
    ], ["lattice", "drop", "cube"], "LATTICE", "DROP", "CUBE"),
    ("mass a trillionth smaller", [("let mass = config.particle_mass.to_f64();", "let mass = config.particle_mass.to_f64() * (1.0 - 1e-12);")], ["lattice"], "LATTICE"),
    ("softening a trillionth larger", [("softening: softening.to_f64(),", "softening: softening.to_f64() * (1.0 + 1e-12),")], ["drop"], "DROP"),
    ("slope a hundred-billionth larger", [("g: -45.0 /", "g: -45.0 * (1.0 + 1e-11) /")], ["cube"], "CUBE"),
    ("the depth told too large by 5e-16 m", [("let value = height - place[1];", "let value = height - place[1] + 5e-16;")], [DEPTH], "DEPTH"),
    # how large a fault of a constant has to be for the step's oracle, with either set of allowances: a print
    *[(f"{what} larger by {size}", [(old, new.replace("SIZE", size))], [], "E")
      for what, old, new in (
          ("mass", "let mass = config.particle_mass.to_f64();", "let mass = config.particle_mass.to_f64() * (1.0 + SIZE);"),
          ("softening", "softening: softening.to_f64(),", "softening: softening.to_f64() * (1.0 + SIZE),"))
      for size in ("1e-14", "1e-13", "1e-12")],
    ("two terms of the slope exchanged", [("(g[0] * g[0] + g[1] * g[1] + g[2] * g[2])", "(g[2] * g[2] + g[1] * g[1] + g[0] * g[0])")], ["c"]),
]
OUTSIDE = (11 + 20, ["--test", "analytic_fluid_f64", "--test", "fluid_f64_state"])
# the tests inside the module take the whole crate's tests to build, so only the faults they are meant for run them
INSIDE = (3, ["--lib", "fluid_f64::"])
FORMER = []
# the last run's stops: test, place and the line of the message
STOPS = []


def run(inside):
    red, count, text = set(), 0, ""
    FORMER.clear()
    STOPS.clear()
    groups = [OUTSIDE, INSIDE] if inside else [OUTSIDE]
    for _, which in groups:
        done = subprocess.run(["cargo", "test", "--release", "--no-fail-fast", *which, "--", "--show-output"],
                              capture_output=True, text=True, encoding="utf-8")
        out = done.stdout + done.stderr
        text += out
        for name, verdict in re.findall(r"^test (?:fluid_f64::tests::)?(\w+) \.\.\. (ok|FAILED)$", out, re.M):
            count += 1
            if verdict == "FAILED":
                red.add(name)
    asked = sum(n for n, _ in groups)
    if count != asked:
        print(text[-6000:])
        sys.exit(f"{count} tests ran, not {asked}")
    STOPS.extend(dict.fromkeys(re.findall(r"^thread '([^']+)'.* panicked at (\S+)\n(.*)$", text, re.M)))
    FORMER.extend(re.findall(r"^(FORMER .*|NEW .*|BOTH LAWS doubles.*|(?:DROP|CUBE) .*(?:passed|red))$", text, re.M))
    return red


def judged(which):
    """What was compared in the last run: a verdict, whether the former limits were passed over, whether the new ones"""
    old = [re.match(r"FORMER \w+: (\d+) compared, (\d+) skipped, .*, (passed|red)$", line)
           for line in FORMER if line.startswith(f"FORMER {which}:")]
    new = [re.match(r"NEW \w+: (\d+) compared, .*?(\d+) outside$", line)
           for line in FORMER if line.startswith(f"NEW {which}:")]
    if not old or not new or not all(old + new) or any(int(m[1]) == 0 for m in old + new):
        return "NOT JUDGED", False, False
    over = [any(m[3] == "red" for m in old), any(int(m[2]) > 0 for m in new)]
    skipped = sum(int(m[2]) for m in old)
    return (f"former {'red' if over[0] else 'passed'} ({skipped} skipped), new {'red' if over[1] else 'passed'}", *over)


def pinned(text):
    """The source with the ends' pins and the identifier filled in from its own run, where they are still zeros"""
    zeros = '[("let go, 250", [0; 32]), ("thrown, 250", [0; 32])]'
    if zeros not in text:
        return text
    out = subprocess.run(["cargo", "test", "--release", "--test", "analytic_fluid_f64", A["c"], "--", "--nocapture"],
                         capture_output=True, text=True, encoding="utf-8")
    out = out.stdout + out.stderr
    found = re.findall(r"ENDS (.+) ([0-9a-f]{64})$", out, re.M)
    folded = re.findall(r"IDENTIFIER ([0-9a-f]{64})$", out, re.M)
    if [n for n, _ in found] != ["let go, 250", "thrown, 250"] or len(folded) != 1:
        print(out[-6000:])
        sys.exit("no ends to pin")
    print("PINNED FOR THIS JOB", found, folded)
    octets = lambda h: "[" + ", ".join("0x" + h[i:i + 2] for i in range(0, 64, 2)) + "]"
    text = text.replace(zeros, "[" + ", ".join(f'("{n}", {octets(h)})' for n, h in found) + "]")
    last = "pub const FLUID_F64_SEMANTICS_ID: [u8; 32] = [0; 32];"
    assert text.count(last) == 1
    return text.replace(last, last.replace("[0; 32]", octets(folded[0])))


def replaced(text, changes, name):
    for old, new in changes:
        assert text.count(old) == 1, (name, old, text.count(old))
        text = text.replace(old, new)
    return text


def main():
    part, parts = int(sys.argv[1]), int(sys.argv[2])
    text = SOURCE.read_text(encoding="utf-8")
    if part >= 0:
        text = pinned(text)
        SOURCE.write_text(text, encoding="utf-8")
    # every fault can be put in before any is tried
    sources = [replaced(text, changes, name) for name, changes, *_ in FAULTS]
    if part < 0:
        print(len(sources), "faults can be put in")
        return
    known = run(True)
    print("WITHOUT A FAULT red:", sorted(known))
    print(*FORMER, sep="\n")
    missed = [line for line in ("NEW E: 112 compared, 0 left out, 0 outside", "NEW LATTICE: 72 compared, 0 outside",
                                "NEW DROP: 10 compared, 0 outside", "NEW CUBE: 6 compared, 0 outside",
                                "NEW DEPTH: 1 compared, 0 outside") if line not in FORMER]
    if missed or not any(line.startswith("FORMER E: 112 compared, 0 skipped, ") for line in FORMER):
        sys.exit(f"without a fault not all is compared: {missed}")
    if part == 0:
        # the oracles have to need the type: all eleven red when it makes no body
        SOURCE.write_text(replaced(text, [(ENTER_NEW, ENTER_NEW + REFUSE)], "no type"), encoding="utf-8")
        red = run(False)
        blind = sorted(k for k in A if A[k] not in red)
        print("WITHOUT THE TYPE not red:", blind)
        SOURCE.write_text(replaced(text, [(IDLE, IDLE + "        if !self.x.is_empty() {\n            return Ok(());\n        }\n")], "no step"), encoding="utf-8")
        red = run(False)
        print("WITH A STEP THAT DOES NOTHING red:", sorted(k for k in A if A[k] in red))
        SOURCE.write_text(text, encoding="utf-8")
        if blind:
            sys.exit("an oracle is green without the type")
    bad = ["without a fault"] if known else []
    tried = 0
    for n, ((name, _, wanted, *former), source) in enumerate(zip(FAULTS, sources)):
        if n % parts != part:
            continue
        SOURCE.write_text(source, encoding="utf-8")
        red = run(bool({COLUMN, NONE, HIGH} & set(wanted)))
        SOURCE.write_text(text, encoding="utf-8")
        tried += 1
        missing = [w for w in wanted if A.get(w, w) not in red]
        short = {v: k for k, v in A.items()}
        print(f"FAULT {name}: red {sorted(short.get(r, r) for r in red)}, wanted {wanted}"
              + (f", NOT RED {missing}" if missing else ""), flush=True)
        if former:
            print(*FORMER, sep="\n", flush=True)
            for which in former:
                state, old, new = judged(which)
                print(f"JUDGED {which}: {state}")
                if state == "NOT JUDGED":
                    bad.append(f"{name}, {which} not judged")
                elif wanted and (old or not new):
                    # a fault made to show that a limit was too wide has to have passed it and to be outside the new one
                    bad.append(f"{name}, {which}")
            if former == ["E"] and state != "NOT JUDGED":
                print("ONLY THE DERIVED ALLOWANCES CATCH IT:" if new and not old else "NO DIFFERENCE BETWEEN THE ALLOWANCES:", name)
            if "offset" in name:
                # the two scenes whose offset a wide bound would have hidden
                for scene in ("DROP 6.8 m/s, place", "DROP 6.8 m/s, speed", "CUBE 0.001 m, place", "CUBE 0.001 m, speed"):
                    if not [line for line in FORMER if line.startswith(scene) and line.endswith("red")]:
                        print("NOT RED", scene)
                        bad.append(name + ", " + scene)
        elif "e" in wanted and not judged("E")[2]:
            print("E RED WITHOUT A NUMBER OUTSIDE:", name, *[line for line in FORMER if line.startswith("NEW E")])
        if not former:
            for test, place, message in STOPS:
                print("    STOP", short.get(test, test), place, message)
            if len({test for test, *_ in STOPS}) < len(red):
                print("    STOP not read for every red test")
        if missing:
            bad.append(name)
    print("TRIED", tried, "of", len(FAULTS), "BAD:", bad)
    sys.exit(1 if bad or tried == 0 else 0)


if __name__ == "__main__":
    main()
