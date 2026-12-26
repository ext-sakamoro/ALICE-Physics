"""The test of the floor's column: red against the source before the column, green with it, red with each fault."""
import pathlib
import re
import subprocess
import sys

SOURCE = pathlib.Path("src/fluid_f64.rs")
TEST = "fluid_f64::tests::the_column_has_the_stored_nodes_of_the_map"
START = "    let lowest = height - step * Fix128::from_int(REACH);"
FAULTS = [
    ("read one node too high", "map.node(0, k, 0)", "map.node(0, k + 1, 0)"),
    ("the map starts half a node lower, at -8.5", START,
     "    let lowest = height - step * Fix128::from_ratio(17, 2);"),
    ("the map starts at minus the kernel radius", START,
     "    let lowest = height - Fix128::from_ratio(KERNEL, 1000);"),
]


def run():
    done = subprocess.run(["cargo", "test", "--release", "--lib", TEST, "--", "--exact", "--nocapture"],
                          capture_output=True, text=True)
    out = done.stdout + done.stderr
    total = re.search(r"test result: \w+\. (\d+) passed; (\d+) failed", out)
    if not total or int(total[1]) + int(total[2]) != 1:
        print(out[-6000:])
        sys.exit("the test did not run")
    said = [l for l in out.splitlines() if l.startswith("COLUMN") or "NotBuilt" in l]
    return total[2] == "1", said


text = SOURCE.read_text(encoding="utf-8")
before = subprocess.run(["git", "show", "HEAD~1:src/fluid_f64.rs"], capture_output=True, text=True, check=True).stdout
assert "fn column(_floor" in before, "the source before the column"
bad = []
SOURCE.write_text(before, encoding="utf-8")
red, said = run()
print("BEFORE THE COLUMN red:", red, said)
if not red or not any("NotBuilt" in l for l in said):
    bad.append("before")
SOURCE.write_text(text, encoding="utf-8")
red, said = run()
print("THE COLUMN red:", red, said)
if red:
    bad.append("the column")
for name, old, new in FAULTS:
    assert text.count(old) == 1, name
    SOURCE.write_text(text.replace(old, new), encoding="utf-8")
    red, said = run()
    print(f"FAULT {name}: red {red}", said)
    # red by the comparison, not by anything before it
    if not red or not said:
        bad.append(name)
SOURCE.write_text(text, encoding="utf-8")
print("FAULTS tried", len(FAULTS), "BAD:", bad)
sys.exit(1 if bad else 0)
