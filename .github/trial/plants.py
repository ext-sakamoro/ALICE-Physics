"""Puts one fault at a time into the trial's step and prints which oracle goes red, with its number."""
import pathlib, re, subprocess, sys

STEP = pathlib.Path("tests/fluid_f64/quick_step.rs")
T = {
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
# name, old text, new text, how often the old text stands there, the oracles that have to go red
PLANTS = [
    ("a pair's correction to one side only", "b[c] -= of;\n                                }\n                            }\n                            self.change[i] = a;\n                        }\n                        for (((p",
     "b[c] -= if i == 0 { 0.0 } else { of };\n                                }\n                            }\n                            self.change[i] = a;\n                        }\n                        for (((p", 1, ["a", "e", "cube"]),
    ("a pair's bond to one side only", "b[c] -= of;\n                            }\n                        }\n                        self.change[i] = a;\n                    }\n                    if CHECK",
     "b[c] -= if i == 0 { 0.0 } else { of };\n                            }\n                        }\n                        self.change[i] = a;\n                    }\n                    if CHECK", 1, ["a", "e", "cube"]),
    ("the floor's push not told", "given[c] += of;", "given[c] += of * 0.999;", 1, ["a"]),
    ("the list's limit doubled", "margin * margin * 0.25 * 0.98", "margin * margin * 0.98", 1, ["b"]),
    ("the list without its margin", "((h + margin) * (h + margin))", "(h * h)", 1, ["b"]),
    ("a pass missing", "for pass in 0..4 {", "for pass in 0..3 {", 1, ["e", "b", "drop"]),
    ("one pass instead of four", "for pass in 0..4 {", "for pass in 0..1 {", 1, ["e", "b", "drop", "cube"]),
    ("viscosity left out", "let of = (other[c] - own[c]) * w - d[c] * *k;", "let of = (other[c] - own[c]) * w * 0.0 - d[c] * *k;", 1, ["e", "cube"]),
    ("cohesion left out", "let of = (other[c] - own[c]) * w - d[c] * *k;", "let of = (other[c] - own[c]) * w - d[c] * *k * 0.0;", 1, ["e", "cube"]),
    ("density kernel a millionth larger", "let w = 315.0 / (64.0 * pi * h3 * h3 * h3);", "let w = 315.000315 / (64.0 * pi * h3 * h3 * h3);", 1, ["lattice", "drop", "cube", "e"]),
    ("slope a millionth larger", "g: (-45.0 / (pi * h3 * h3))", "g: (-45.000045 / (pi * h3 * h3))", 1, ["e", "cube"]),
    ("the neighbours' density for one of a pair only", "b[3] += *w;", "b[3] += *w * 0.0;", 1, ["lattice", "cube", "e"]),
    ("one multiplier of a pair", "let k = own + self.lambda[j];\n                                let b", "let k = own * 2.0;\n                                let b", 1, ["e"]),
    ("the multiplier of the partner left out", "let k = own + self.lambda[j];\n                                let b", "let k = own;\n                                let b", 1, ["e", "cube"]),
    ("multiplier a millionth larger", "-over / (s + law.floor)", "-over * 1.000001 / (s + law.floor)", 1, ["drop", "cube", "e"]),
    ("softening left out", "-over / (s + law.floor)", "-over / (s + 0.0 * law.floor)", 1, ["drop", "cube", "e"]),
    ("weight a millionth larger", "fall: (s.pull * dt)", "fall: (s.pull * dt * 1.000001)", 1, ["a", "fall", "e"]),
    ("the contact leaves the speed", "stopped -= v[1];\n                            p[1] = 0.0;\n                            v[1] = 0.0;",
     "stopped -= v[1] * 0.0;\n                            p[1] = 0.0;", 1, ["e"]),
    ("nothing below the lowest node", "let f = if a == 1 && f < 0.0 { 0.0 } else { f };", "", 1, ["far", "deep"]),
    ("the lowest node left out", "let f = if a == 1 && f < 0.0 { 0.0 } else { f };", "let f = if a == 1 && f < 1.0 { 1.0 } else { f };", 1, ["far"]),
    ("the highest cell left out", "if !(f >= 0.0 && f <= (self.dims[a] - 1) as $t) {", "if !(f >= 0.0 && f <= (self.dims[a] - 1 - usize::from(a == 1)) as $t) {", 1, ["e"]),
    ("a fused multiply-add in the pair loop", "a[c] += of;\n                                    b[c] -= of;", "a[c] = d[c].mul_add(k, a[c]);\n                                    b[c] -= of;", 1, ["c"]),
    ("two terms of the density's slope exchanged", "let s = sum[4] + (g[0] * g[0] + g[1] * g[1] + g[2] * g[2]);", "let s = sum[4] + (g[2] * g[2] + g[1] * g[1] + g[0] * g[0]);", 1, ["c"]),
]


def run():
    done = subprocess.run(
        ["cargo", "test", "--release", "--test", "analytic_fluid_f64", "--", "--nocapture", "--test-threads=4"],
        capture_output=True, text=True)
    out = done.stdout + done.stderr
    ends = dict(re.findall(r"^test (\w+) .*?(ok|FAILED)$", out, re.M))
    # with the output shown, the verdict may stand on a line of its own
    red = set(re.findall(r"^    (\w+)$", out, re.M)) & set(T.values())
    total = re.search(r"test result: \w+\. (\d+) passed; (\d+) failed", out)
    if not total or int(total[1]) + int(total[2]) != len(T):
        print(out[-6000:])
        sys.exit("the tests did not run")
    if int(total[2]) != len(red):
        print(out[-6000:])
        sys.exit("the failed tests are not the ones named")
    rows = [l for l in out.splitlines() if re.match(r"(MOMENTUM|PAIRS|LEFT OUT|BOTH LAWS|FALL|LATTICE|DROP|CUBE|WEIGHT|FAR|DEEP|ENDS)", l) or "panicked" in l]
    return red, rows, out


red, rows, out = run()
print("WITHOUT A PLANT red:", sorted(red))
print("\n".join(rows))
ends = [l for l in rows if l.startswith("ENDS")]
assert len(ends) == 2, "two ends"
# until the pins are written, the bits are compared with those of the run without a plant
bad = sorted(red - {T["c"]})
text = STEP.read_text()
if "--first" in sys.argv:
    sys.exit(1 if bad else 0)
for name, old, new, often, wanted in PLANTS:
    if not wanted:
        continue
    assert text.count(old) == often, (name, text.count(old))
    STEP.write_text(text.replace(old, new))
    red, rows, out = run()
    STEP.write_text(text)
    red.discard(T["c"])
    if [l for l in rows if l.startswith("ENDS")] != ends:
        red.add(T["c"])
    names = sorted(k for k, v in T.items() if v in red)
    missing = [w for w in wanted if w not in names]
    print(f"\nPLANT {name}: red {names}, wanted {wanted}" + (f", NOT RED {missing}" if missing else ""))
    for l in rows:
        if re.match(r"(MOMENTUM steps|MOMENTUM thrown, 250|PAIRS counted|BOTH LAWS (places|speeds|numbers)|FALL|LATTICE|DROP worst|CUBE|WEIGHT|FAR numbers|DEEP|ENDS)", l) or "panicked" in l:
            print("   ", l[:260])
    if missing:
        bad.append(name)
print("\nBAD:", bad)
sys.exit(1 if bad else 0)
