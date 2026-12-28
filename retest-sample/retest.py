"""Recorded survivors of the unit tests, tested again against every test of the crate.

list <group>        the drawn mutants of the group are selected, and no other; nothing is built
run <group> <out>   the unmutated tree and each mutant on the unit tests and every integration test, the run
                    ending at a mutant's first failed test; then the doctests for each mutant still alive
"""
import collections
import json
import os
import pathlib
import re
import subprocess
import sys
import tempfile
import time

HERE = pathlib.Path(__file__).resolve().parent
PLAN = json.loads((HERE / "drawn.json").read_text(encoding="utf-8"))
PACKAGE = "alice-physics-core"
FEATURES = ["--features", "mpm2d"]
STOP = "--max-fail=1:immediate"
ANSI = re.compile(r"\x1b\[[0-9;]*m")
NEXT = re.compile(r"^\s*(?:TRY \d+ )?([A-Z][A-Z0-9-]*(?: \+ [A-Z-]+)?)\s+\[\s*[0-9.]+s\]\s+(?:\(\s*\S+\s*\)\s+)?(\S+)\s+(\S+)\s*$")
PASSED = ("PASS", "LEAK")  # a leaked handle is a pass there


def states(text):
    """[(state, target, test)] of a nextest log, in the order printed, each test once."""
    seen, out = set(), []
    for line in ANSI.sub("", text).split("\n"):
        if m := NEXT.match(re.sub(r"\(\s*(\d+)/\s*(\d+)\s*\)", r"(\1/\2)", line)):
            state, binary, name = m.groups()
            if state not in ("SLOW", "START", "SETUP") and (binary, name) not in seen:
                seen.add((binary, name))
                out.append((state, binary, name))
    return out


def exact(name):
    return "^" + re.sub(r"([\\.+*?()|\[\]{}^$])", r"\\\1", name) + "$"


def selection(names):
    """`--re` alone lets the struct field mutants of a file through, so a diff that marks only the drawn lines
    goes with it."""
    lines = collections.defaultdict(set)
    for name in names:
        file, line, _ = name.split(":", 2)
        lines[file].add(int(line))
    diff = ""
    for file, at in sorted(lines.items()):
        text = pathlib.Path(file).read_text(encoding="utf-8").split("\n")
        diff += f"--- a/{file}\n+++ b/{file}\n"
        diff += "".join(f"@@ -{n - 1 - k},0 +{n},1 @@\n+{text[n - 1]}\n" for k, n in enumerate(sorted(at)))
    path = pathlib.Path(tempfile.mkdtemp()) / "drawn.diff"
    path.write_text(diff, encoding="utf-8")
    return ["--in-diff", str(path), *(a for f in sorted(lines) for a in ("--file", f)),
            *(a for n in names for a in ("--re", exact(n)))]


def group(which):
    g = PLAN["groups"][which]
    assert g["alive"] and g["control"], "nothing drawn"
    return g["alive"], g["control"]


def listing(which):
    alive, control = group(which)
    want = sorted([*alive, control])
    done = subprocess.run(["cargo", "mutants", "--list", "--json", *selection(want)], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr[-3000:]
    names = sorted(m["name"] for m in json.loads(done.stdout))
    print(f"list {which}: {len(want)} drawn, {len(names)} listed, {'ok' if names == want else 'BAD'}",
          sorted(set(names) ^ set(want)), flush=True)
    return names == want


def doctests(label, out):
    log = pathlib.Path(out) / f"doc-{label}.log"
    began = time.monotonic()
    with open(log, "w", encoding="utf-8") as f:
        code = subprocess.run(["cargo", "test", "--doc", "--no-fail-fast", "--profile", "ci-test", "-p", PACKAGE, *FEATURES],
                              stdout=f, stderr=subprocess.STDOUT).returncode
    text = ANSI.sub("", log.read_text(encoding="utf-8", errors="replace"))
    rows = [tuple(map(int, m)) for m in re.findall(r"^test result: .*? (\d+) passed; (\d+) failed", text, re.M)]
    passed, failed = sum(r[0] for r in rows), sum(r[1] for r in rows)
    print(f"doctests {label}: exit {code}, {passed} passed, {failed} failed, {time.monotonic() - began:.0f} s", flush=True)
    return code, passed, failed


def run(which, out):
    if not listing(which):
        return 1
    alive, control = group(which)
    want = [*alive, control]
    began = time.monotonic()
    # stopped before the job's own limit, so that what was tested is written; what is missing then reads BAD
    code = subprocess.run(["timeout", "--signal=INT", "--kill-after=10m", "270m", "cargo", "mutants", "--test-tool", "nextest",
                           *selection(want), "--timeout-multiplier", "3", "--minimum-test-timeout", "60",
                           "--build-timeout-multiplier", "3", "-j", "1", "--output", out, *FEATURES,
                           "--cargo-arg=--tests", "--", STOP]).returncode
    wall = time.monotonic() - began
    root = pathlib.Path(out) / "mutants.out"
    rows = json.loads((root / "outcomes.json").read_text(encoding="utf-8"))["outcomes"]
    bad, verdict, base = [], {}, set()
    for r in rows:
        now = states((root / r["log_path"]).read_text(encoding="utf-8", errors="replace"))
        ok = {(t, n) for s, t, n in now if s in PASSED}
        took = {p["phase"]: round(p["duration"]) for p in r["phase_results"]}
        if r["scenario"] == "Baseline":
            base = ok
            targets = {t for t, _ in base}
            print(f"unmutated: {r['summary']}, {len(base)} tests of {len(targets)} targets passed, {took}", flush=True)
            if r["summary"] != "Success" or len(base) < 5000 or len(targets) < 300 or len(ok) != len(now):
                bad.append("the unmutated run is not whole")
            continue
        name = r["scenario"]["Mutant"]["name"]
        # a test the runner ended (SIGTERM) did not fail; one that died of another signal did
        first = next(((t, n) for s, t, n in now if s not in (*PASSED, "SIGTERM")), None)
        got, why = r["summary"], ""
        if got == "CaughtMutant" and first not in base:
            why = "caught without a failed test that passes unmutated"
        elif got == "MissedMutant" and ok != base:
            why = f"alive, but {len(base - ok)} tests did not run"
        elif got == "Timeout" and first:
            got = "CaughtMutant"
        elif got not in ("CaughtMutant", "MissedMutant", "Timeout"):
            why = f"no verdict: {got}"
        verdict[name] = {"verdict": got, "first": first, "seconds": took, "diff": r["diff_path"]}
        if why:
            bad.append(f"{name}: {why}")
        print(f"ROW {'BAD ' + why if why else 'ok'} | {name} | {got} | first failed {first} | {took}", flush=True)
    missing = sorted(set(want) - set(verdict))
    if missing or set(verdict) - set(want):
        bad.append(f"not tested: {missing}, not drawn: {sorted(set(verdict) - set(want))}")
    if verdict.get(control, {}).get("verdict") != "CaughtMutant":
        bad.append(f"the control was not caught: {control}")
    left = [n for n in alive if verdict.get(n, {}).get("verdict") == "MissedMutant"]
    if left:
        code0, whole, failed = doctests("unmutated", out)
        if code0 or failed or not whole:
            bad.append("the unmutated doctests are not whole")
        for k, name in enumerate(left):
            file = name.split(":")[0]
            # the diff's second header line is the mutant's name, not a path: git apply refuses it
            subprocess.run(["patch", "--fuzz=0", file, str((root / verdict[name]["diff"]).resolve())], check=True)
            assert subprocess.run(["git", "diff", "--quiet", "--", file]).returncode == 1, "the mutant is not in the tree"
            c, p, f = doctests(f"{which}-{k}", out)
            subprocess.run(["git", "checkout", "--", file], check=True)
            if f and p + f == whole:
                verdict[name]["verdict"] = "CaughtByDoctest"
            elif c or p != whole:
                bad.append(f"{name}: doctests gave no verdict (exit {c}, {p} passed, {f} failed of {whole})")
            print(f"DOC {name} | {verdict[name]['verdict']}", flush=True)
    counts = collections.Counter(verdict[n]["verdict"] for n in alive if n in verdict)
    by_file = collections.defaultdict(collections.Counter)
    for n in alive:
        by_file[n.split(":")[0]][verdict.get(n, {}).get("verdict", "not tested")] += 1
    (pathlib.Path(out) / "verdicts.json").write_text(json.dumps(verdict, indent=1), encoding="utf-8")
    print(f"group {which}: {sum(counts.values())} of {len(alive)} compared, {dict(counts)}, exit {code}, {wall:.0f} s")
    for f, c in sorted(by_file.items()):
        print(f"  {f}: {dict(c)}")
    print("BAD " + "; ".join(bad) if bad else "whole")
    return 1 if bad or not counts else 0


if __name__ == "__main__":
    os.environ["CARGO_TERM_COLOR"] = "never"
    sys.exit({"list": lambda g: 0 if listing(g) else 1, "run": run}[sys.argv[1]](*sys.argv[2:]))
