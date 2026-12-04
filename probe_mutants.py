"""Mutants of the restitution change, in a checkout of its own: each is applied, the suites are run, the file is
restored from git, and the failing test names are written per mutant. Nothing is committed.
"""
import subprocess
import sys
from pathlib import Path

WT = Path(sys.argv[1])
OUT = Path(sys.argv[2])
TARGET = sys.argv[3]
SOLVER = "src/solver.rs"
TGS = "src/solver_tgs_hooks_6dof_oriented.rs"
SNAP = "src/solver/world_snapshot.rs"

MUTANTS = [
    ("baseline", None, None, None),
    ("reach-is-left-alone", SOLVER,
     "            if gap <= carry.left + self.pair_reach(i, h) {",
     "            if gap <= carry.left {"),
]

SUITES = [
    ["--test", "analytic_restitution_pair", "--no-fail-fast"],
]


def run(args):
    env = dict(**__import__("os").environ, CARGO_TARGET_DIR=TARGET)
    return subprocess.run(["cargo", "test"] + args, cwd=WT, env=env, capture_output=True, text=True)


def clean():
    out = subprocess.run(["git", "status", "--porcelain"], cwd=WT, capture_output=True, text=True).stdout
    return out.strip() == ""


assert clean(), "the checkout is not clean"
lines = []
for name, path, old, new in MUTANTS:
    if path is not None:
        p = WT / path
        s = p.read_text(encoding="utf-8")
        if s.count(old) != 1:
            lines.append(f"{name}\tNOT APPLIED ({s.count(old)} matches)")
            continue
        p.write_text(s.replace(old, new), encoding="utf-8")
    failed, ran, broken = [], 0, False
    for suite in SUITES:
        r = run(suite)
        text = r.stdout + r.stderr
        if "error: could not compile" in text or "error[E" in text:
            broken = True
            failed.append("DOES NOT COMPILE: " + next((l for l in text.splitlines() if l.startswith("error")), ""))
            break
        for l in text.splitlines():
            if l.startswith("test ") and l.rstrip().endswith("FAILED"):
                failed.append(l.split()[1])
            if l.startswith("test result:"):
                ran += int(l.split("passed;")[0].split()[-1]) + int(l.split("failed;")[0].split()[-1])
    if path is not None:
        subprocess.run(["git", "checkout", "--", path], cwd=WT, check=True)
        assert clean(), f"{name}: the checkout did not come back clean"
    lines.append(f"{name}\tran {ran}\t{'; '.join(sorted(set(failed))) if failed else 'NOTHING FAILED'}")
    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
print("\n".join(lines))
