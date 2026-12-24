"""One recorded survivor against every test target the first pass did not run in full, plus the doctests: the real
minutes of such a retest.

targets             the targets of the retest and the mutant, listed only, nothing is built
targets run <out>   the same, then the unmutated tree and the mutant, one after the other, each on every target
doc <out>           the doctests on the unmutated tree and with the mutant's diff applied
"""
import json
import os
import pathlib
import re
import subprocess
import sys
import time

import check

NAME = "src/math.rs:1033:45: replace | with ^ in Fix128::checked_div"
PACKAGE = "alice-physics-core"
# all 12 functions the first pass left out are in this file, so it counts as not run
CUT = "analytic_self_contact"
# the second axis of the weekly run, on top of what the first pass needed
FEATURES = [*check.PLAN["features"], "parallel", "gpu-solver-bridge", "simd"]
check.PLAN["features"] = FEATURES


def targets():
    """(targets to run, targets the first pass ran in full); together every test file these features can build."""
    done = subprocess.run(["cargo", "metadata", "--no-deps", "--format-version", "1"], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr[-3000:]
    package = next(p for p in json.loads(done.stdout)["packages"] if p["name"] == PACKAGE)
    files = {t["name"]: t for t in package["targets"] if t["kind"] == ["test"]}
    every = {n for n, t in files.items() if set(t.get("required-features", [])) <= {"std", *FEATURES}}
    first = set(check.PLAN["tests"])
    text = pathlib.Path(files[CUT]["src_path"]).read_text(encoding="utf-8")
    elsewhere = [s for s in check.PLAN["skip"] if not re.search(rf"\bfn {re.escape(s.split('::')[-1])}\b", text)]
    full = first - {CUT}
    todo = every - full
    good = first <= every and not elsewhere and CUT in todo and todo | full == every and not todo & full and len(todo) > 300
    print(f"targets: {len(files)} test files, {len(every)} with these features, {len(full)} run in full by the first "
          f"pass, {len(todo)} to run; left out tests outside {CUT}: {elsewhere}; {'ok' if good else 'BAD'}", flush=True)
    assert good
    return sorted(todo), sorted(full)


def only_the_mutant():
    check.PLAN["groups"]["survivor"] = [m for g in list(check.PLAN["groups"].values()) for m in g if m["name"] == NAME]
    assert [m["was"] for m in check.PLAN["groups"]["survivor"]] == ["MissedMutant"]
    return check.listing("survivor") == 0


def full_run(out):
    todo, _ = targets()
    if not only_the_mutant():
        return 1
    began = time.monotonic()
    code = subprocess.run(["cargo", "mutants", "--test-tool", "nextest", *check.selection("survivor"),
                           "--timeout-multiplier", "3", "--minimum-test-timeout", "60", "--build-timeout-multiplier", "3",
                           "-j", "1", "--output", out, "--features", ",".join(FEATURES),
                           *(f"--cargo-arg=--test={t}" for t in todo), "--", check.STOP]).returncode
    wall = time.monotonic() - began
    root, rows = check.outcomes(out)
    ran, took = {}, {}
    for r in rows:
        side = "unmutated" if r["scenario"] == "Baseline" else "mutant"
        if side == "mutant" and r["scenario"]["Mutant"]["name"] != NAME:
            side = "another mutant"
        log = (root / r["log_path"]).read_text(encoding="utf-8", errors="replace")
        now = check.next_tests(log)
        ran[side] = {(t, n) for s, t, n in now if s in check.PASSED}
        took[side] = {p["phase"]: round(p["duration"]) for p in r["phase_results"]}
        summary = re.findall(r"^\s*Summary \[.*$", check.ANSI.sub("", log), re.M)
        silent = sorted(set(todo) - {t for _, t, _ in now})
        print(f"ROW {side}: {r['summary']}, {len(ran[side])} passed, not passed "
              f"{[x for x in now if x[0] not in check.PASSED][:20]}, {took[side]} s, stop {check.stopped(r)}")
        print(f"    summary line {summary}; {len(silent)} targets without a test that ran: {silent}", flush=True)
    base = ran.get("unmutated", set())
    verdict = {0: "caught", 2: "survived"}.get(code, "no verdict")
    good = (set(ran) == {"unmutated", "mutant"} and len(base) > 500 and {t for t, _ in base} <= set(todo)
            and all(check.stopped(r) for r in rows if r["scenario"] != "Baseline")
            and rows[0]["scenario"] == "Baseline" and rows[0]["summary"] == "Success"
            and (verdict == "caught" or (verdict == "survived" and ran["mutant"] == base)))
    print(f"retest: {verdict}, exit {code}, {wall:.0f} s in all, {took}, {'ok' if good else 'BAD'}")
    return 0 if good else 1


def doc(out):
    """`--doc` refuses `--no-run`, and without a target cargo-mutants builds every test file first, so the doctests
    are run by cargo itself with the mutant's own diff."""
    diffs = sorted((pathlib.Path(out) / "mutants.out" / "diff").glob("*.diff"))
    assert len(diffs) == 1, diffs
    changed = [line for line in diffs[0].read_text(encoding="utf-8").split("\n") if re.match(r"[+-](?![+-]{2} )", line)]
    print("\n".join(changed))
    assert len(changed) == 2
    counts = []
    for side in ("unmutated", "mutant"):
        if side == "mutant":
            # the diff's second header line is the mutant's name, not a path: git apply refuses it
            subprocess.run(["patch", "--fuzz=0", NAME.split(":")[0], str(diffs[0].resolve())], check=True)
            told = subprocess.run(["git", "diff", "-U0", "--", "src"], capture_output=True, text=True, check=True).stdout
            assert [x for x in told.split("\n") if re.match(r"[+-](?![+-]{2} )", x)] == changed, told
        code, took, text = check.run(["cargo", "test", "--doc", "--profile", "ci-test", "-p", PACKAGE,
                                      "--features", ",".join(FEATURES)], pathlib.Path(out) / f"doc-{side}.log")
        lines = [tuple(map(int, m)) for m in re.findall(
            r"^test result: .*? (\d+) passed; (\d+) failed; (\d+) ignored", check.ANSI.sub("", text), re.M)]
        passed, failed = sum(x[0] for x in lines), sum(x[1] for x in lines)
        counts.append((code, passed, failed))
        print(f"ROW doctests, {side}: exit {code}, {passed} passed, {failed} failed, {took:.0f} s with the build")
        if code and not failed:
            print(text[-3000:])
    (code, passed, failed), (m_code, m_passed, m_failed) = counts
    good = code == 0 and passed > 0 and failed == 0 and m_passed + m_failed == passed and (m_code != 0) == (m_failed > 0)
    print(f"doctests: {'caught' if m_failed else 'survived'}, {'ok' if good else 'BAD'}")
    return 0 if good else 1


if __name__ == "__main__":
    os.environ["CARGO_TERM_COLOR"] = "never"
    if sys.argv[1:] == ["targets"]:
        names, _ = targets()
        print("\n".join(names))
        sys.exit(0 if only_the_mutant() else 1)
    sys.exit(full_run(sys.argv[3]) if sys.argv[1:3] == ["targets", "run"] else doc(sys.argv[2]))
