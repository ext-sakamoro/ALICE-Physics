"""Mutants of one recorded run, tested again with a runner that ends at the first failed test.

smoke               the stop itself on two small crates: a failing and an endless test, then an endless one alone
baseline <out>      the unmutated tree with cargo test and with nextest: the same tests, none failing
list <group> ...    the planned mutants are selected, and no other
run <group> ...     the group's mutants; every verdict and first failed test against the recorded run
"""
import collections
import json
import math
import os
import pathlib
import re
import subprocess
import sys
import tempfile
import time

HERE = pathlib.Path(__file__).resolve().parent
PLAN = json.loads((HERE / "plan.json").read_text(encoding="utf-8"))
STOP = "--max-fail=1:immediate"
ANSI = re.compile(r"\x1b\[[0-9;]*m")
NEXT = re.compile(r"^\s*(?:TRY \d+ )?([A-Z][A-Z0-9-]*(?: \+ [A-Z-]+)?)\s+\[\s*[0-9.]+s\]\s+(?:\(\s*\S+\s*\)\s+)?(\S+)\s+(\S+)\s*$")
PASSED = ("PASS", "LEAK")  # a leaked handle is a pass there
SELECT = ["--lib", *(f"--test={t}" for t in PLAN["tests"])]
SKIPS = ["--exact", *(a for s in PLAN["skip"] for a in ("--skip", s))]


def leave_out(names):
    """The same skips for nextest, as a filter expression: 0.9.154 reads `-- --exact --skip x` and, with no other
    pattern, leaves nothing out (`resolve` in test_filter.rs returns All when only the exact list is filled)."""
    return ["-E", "not (" + " | ".join(f"test(={n})" for n in names) + ")"]


def misnamed(names, opts=(), cwd=None):
    """The names that are not exactly one test, ignored tests included. nextest says nothing about such a name."""
    done = subprocess.run(["cargo", "nextest", "list", "--run-ignored", "all", "--message-format", "oneline", *opts,
                           "-E", " | ".join(f"test(={n})" for n in names)], cwd=cwd, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr[-3000:]
    found = collections.Counter(line.split()[-1] for line in ANSI.sub("", done.stdout).splitlines() if line.strip())
    return [n for n in names if found[n] != 1]



def cargo_tests(text):
    """{(target, test): ok | FAILED | started | ignored} of a cargo test log."""
    target, out = None, {}
    for line in ANSI.sub("", text).split("\n"):
        if m := re.search(r"Running .*?/deps/([a-z0-9_]+)-[0-9a-f]{16}", line):
            target = m[1]
        elif m := re.match(r"test (\S+) has been running for over", line):
            out.setdefault((target, m[1]), "started")
        elif m := re.match(r"test (\S+)(?: - should panic)? \.\.\. (ok|FAILED|ignored)", line):
            out[target, m[1]] = m[2]
    return out


def next_tests(text):
    """[(state, target, test)] of a nextest log, in the order printed, each test once."""
    seen, out = set(), []
    for line in ANSI.sub("", text).split("\n"):
        if m := NEXT.match(re.sub(r"\(\s*(\d+)/\s*(\d+)\s*\)", r"(\1/\2)", line)):
            state, binary, name = m.groups()
            if state in ("SLOW", "START", "SETUP"):
                continue
            target = binary.split("::", 1)[1] if "::" in binary else binary.replace("-", "_")
            if (target, name) not in seen:
                seen.add((target, name))
                out.append((state, target, name))
    return out


def run(argv, log, **kw):
    print("$", " ".join(argv)[:400], flush=True)
    began = time.monotonic()
    with open(log, "w", encoding="utf-8") as f:
        code = subprocess.run(argv, stdout=f, stderr=subprocess.STDOUT, **kw).returncode
    return code, time.monotonic() - began, pathlib.Path(log).read_text(encoding="utf-8", errors="replace")


def outcomes(out):
    root = pathlib.Path(out) / "mutants.out"
    return root, json.loads((root / "outcomes.json").read_text(encoding="utf-8"))["outcomes"]


def stopped(outcome):
    argv = [p["argv"] for p in outcome["phase_results"] if p["phase"] == "Test"]
    return bool(argv) and all("nextest" in a and STOP in a for a in argv)


def endless():
    """A mutant that makes a test endless while none fails: the limit, read as no verdict."""
    with tempfile.TemporaryDirectory() as d:
        root = pathlib.Path(d) / "small"
        (root / "src").mkdir(parents=True)
        (root / "Cargo.toml").write_text('[package]\nname = "small"\nversion = "0.1.0"\nedition = "2021"\n')
        (root / "src/lib.rs").write_text(
            "pub fn done(x: u32) -> bool {\n    x > 3\n}\n\n#[cfg(test)]\nmod tests {\n    #[test]\n    fn passes() {}\n\n    #[test]\n    fn left_out() {}\n\n"
            "    #[test]\n    fn endless() {\n        let mut x = 0u32;\n        while !super::done(x) {\n"
            "            x = x.saturating_add(1);\n        }\n    }\n}\n")
        wrong = misnamed(["tests::left_out", "tests::no_such_test"], cwd=root)
        print("not exactly one test:", wrong)
        code, _, text = run(["cargo", "mutants", "--test-tool", "nextest", "--re", "with false", "--timeout", "20", "-j", "1",
                             "--output", d, "--", STOP, *leave_out(["tests::left_out"])], f"{d}/log", cwd=root)
        print(text)
        out, rows = outcomes(d)
        rows = [r for r in rows if r["scenario"] != "Baseline"]
        good = len(rows) == 1 and code == 3 and wrong == ["tests::no_such_test"]
        for r in rows:
            log = (out / r["log_path"]).read_text(encoding="utf-8")
            print(log[-1500:])
            now = next_tests(log)
            _, got, first, why = judge("Timeout", r["summary"], {("small", "tests::endless"): "started"}, now, set())
            print("states", now, "->", got, first, why)
            good = good and r["summary"] == "Timeout" and stopped(r) and got == "none" and first is None and not why
            good = good and {n for _, _, n in now} == {"tests::passes", "tests::endless"}
        print(f"endless: {len(rows)} mutant, exit {code}, {'ok' if good else 'BAD'}")
        return 0 if good else 1


def smoke():
    return stop_at_failure() | endless()


def stop_at_failure():
    with tempfile.TemporaryDirectory() as d:
        root = pathlib.Path(d) / "small"
        (root / "src").mkdir(parents=True)
        (root / "Cargo.toml").write_text('[package]\nname = "small"\nversion = "0.1.0"\nedition = "2021"\n')
        (root / "src/lib.rs").write_text(
            "pub fn next(x: u32) -> u32 {\n    x + 1\n}\n\n#[cfg(test)]\nmod tests {\n    #[test]\n    fn fails() {\n"
            "        std::thread::sleep(std::time::Duration::from_secs(2));\n        assert_eq!(super::next(1), 2);\n    }\n\n"
            "    #[test]\n    fn endless() {\n        while super::next(3) != 4 {\n            std::hint::spin_loop();\n        }\n    }\n}\n")
        code, _, text = run(["cargo", "mutants", "--test-tool", "nextest", "--timeout", "120", "-j", "1", "--output", d,
                             "--", STOP], f"{d}/log", cwd=root)
        print(text)
        out, rows = outcomes(d)
        rows = [r for r in rows if r["scenario"] != "Baseline"]
        longest = max(p["duration"] for r in rows for p in r["phase_results"] if p["phase"] == "Test")
        failed = []
        for r in rows:
            log = (out / r["log_path"]).read_text(encoding="utf-8")
            print(log[-1500:])
            failed.append([n for s, _, n in next_tests(log) if s not in (*PASSED, "SIGTERM")])
        good = (code == 0 and len(rows) >= 2 and all(r["summary"] == "CaughtMutant" and stopped(r) for r in rows)
                and all(f == ["tests::fails"] for f in failed) and longest < 60)
        print(f"smoke: {len(rows)} mutants, longest test phase {longest:.1f} s, failed {failed}, exit {code}, {'ok' if good else 'BAD'}")
        return 0 if good else 1


def baseline(out):
    out = pathlib.Path(out)
    out.mkdir(parents=True, exist_ok=True)
    feats = ["--features", ",".join(PLAN["features"])]
    code, built, text = run(["cargo", "test", "--no-run", "--profile", "ci-test", *feats, *SELECT], out / "build.log")
    assert code == 0, text[-3000:]
    c_code, c_took, c_text = run(["cargo", "test", "--no-fail-fast", "--profile", "ci-test", "--verbose", *feats, *SELECT, "--", *SKIPS],
                                 out / "cargo.log")
    code, again, text = run(["cargo", "nextest", "run", "--no-run", "--cargo-profile", "ci-test", *feats, *SELECT], out / "build2.log")
    assert code == 0, text[-3000:]
    wrong = misnamed(PLAN["skip"], ["--cargo-profile", "ci-test", *feats, *SELECT])
    print(f"{len(PLAN['skip'])} names to leave out, not exactly one test: {wrong}")
    n_code, n_took, n_text = run(["cargo", "nextest", "run", "--max-fail=all", "--cargo-profile", "ci-test", *feats, *SELECT,
                                  *leave_out(PLAN["skip"])], out / "nextest.log")
    listed = cargo_tests(c_text)
    ignored = [k for k, v in listed.items() if v == "ignored"]
    a = {k: v for k, v in listed.items() if v != "ignored"}
    b = {(t, n): s for s, t, n in next_tests(n_text)}
    lines = re.findall(r"^test result: .*? (\d+) passed; (\d+) failed; (\d+) ignored; \d+ measured; (\d+) filtered out", ANSI.sub("", c_text), re.M)
    passed, _, ign, cut = (sum(int(row[i]) for row in lines) for i in range(4))
    plain = ANSI.sub("", n_text)
    summary = re.search(r"Summary \[.*?\]\s+(\d+) tests? run: (\d+) passed", plain)
    skipped = re.search(r"Summary \[.*?\].*?(\d+) skipped", plain)
    print(f"build {built:.0f} s, second build {again:.0f} s")
    print(f"cargo test: exit {c_code}, {c_took:.0f} s, {passed} passed / {ign} ignored / {cut} left out by its result lines, "
          f"{len(a)} names run, {len(ignored)} names ignored, not ok {[k for k, v in a.items() if v != 'ok'][:20]}")
    print(f"nextest:    exit {n_code}, {n_took:.0f} s, {summary and summary.groups()} run/passed, {skipped and skipped[1]} not run, "
          f"{len(b)} names, not PASS {[(k, v) for k, v in b.items() if v != 'PASS'][:20]}")
    print("only cargo test:", sorted(a.keys() - b.keys())[:20], "only nextest:", sorted(b.keys() - a.keys())[:20])
    good = (c_code == n_code == 0 and not wrong and cut == len(PLAN["skip"]) and len(a) > 3000 and a.keys() == b.keys() and passed == len(a) and ign == len(ignored)
            and summary and skipped and int(summary[1]) == int(summary[2]) == len(b) and int(skipped[1]) == ign + cut
            and set(a.values()) == {"ok"} and set(b.values()) <= set(PASSED))
    (out / "baseline.json").write_text(json.dumps({"tests": sorted(b), "seconds": n_took, "cargo_seconds": c_took}))
    print("baseline", "ok" if good else "BAD")
    return 0 if good else 1


def exact(name):
    return "^" + re.sub(r"([\\.+*?()|\[\]{}^$])", r"\\\1", name) + "$"


def judge(old, new, before, now, tests):
    """(expected, got, first failed test, objections) of one mutant: a failed test = caught, whatever came after;
    the limit without one = no verdict."""
    old_failed = any(v == "FAILED" for v in before.values())
    expect = {"CaughtMutant": "caught", "MissedMutant": "missed", "Timeout": "caught" if old_failed else "none"}[old]
    got = {"CaughtMutant": "caught", "MissedMutant": "missed", "Timeout": "none"}.get(new, new)
    # a test the runner ended (SIGTERM) did not fail; one that died of another signal did
    first = next(((t, n) for s, t, n in now if s not in (*PASSED, "SIGTERM")), None)
    why = []
    if got != expect:
        why.append(f"verdict {got}, was {expect}")
    if got == "caught" and first not in tests:
        why.append(f"no failed test that passes unmutated: {first}")
    if got == "caught" and before.get(first) == "ok":
        why.append(f"{first} passed in the recorded run")
    if got == "none" and first:
        why.append(f"limit reached although {first} failed")
    if got == "missed" and {(t, n) for s, t, n in now if s in PASSED} != tests:
        why.append("missed, but not every test ran")
    return expect, got, first, why


def selection(which):
    """The options that pick the group's mutants. `--re` alone does not: 27.1.0 pushes the struct field mutants of a
    file without looking at it (src/visit.rs), so a diff that marks only the planned lines goes with it."""
    lines = collections.defaultdict(set)
    for name in (m["name"] for m in PLAN["groups"][which]):
        file, line, _ = name.split(":", 2)
        lines[file].add(int(line))
    diff = ""
    for file, at in sorted(lines.items()):
        text = pathlib.Path(file).read_text(encoding="utf-8").split("\n")
        diff += f"--- a/{file}\n+++ b/{file}\n"
        diff += "".join(f"@@ -{n - 1 - k},0 +{n},1 @@\n+{text[n - 1]}\n" for k, n in enumerate(sorted(at)))
    path = pathlib.Path(tempfile.mkdtemp()) / "planned.diff"
    path.write_text(diff, encoding="utf-8")
    return ["--in-diff", str(path), *(a for f in sorted(lines) for a in ("--file", f)),
            *(a for m in PLAN["groups"][which] for a in ("--re", exact(m["name"])))]


def listing(*groups):
    """The planned names and no other, group by group; builds nothing."""
    bad = 0
    for which in groups:
        want = sorted(m["name"] for m in PLAN["groups"][which])
        done = subprocess.run(["cargo", "mutants", "--list", "--json", *selection(which)], capture_output=True, text=True)
        assert done.returncode == 0, done.stderr[-3000:]
        names = sorted(m["name"] for m in json.loads(done.stdout))
        print(f"list {which}: {len(want)} planned, {len(names)} listed, {'ok' if names == want else 'BAD'}",
              sorted(set(names) ^ set(want)), flush=True)
        bad += not want or names != want
    return 1 if bad else 0


def group(which, base, recorded, out):
    want = {m["name"]: m for m in PLAN["groups"][which]}
    base = json.loads(pathlib.Path(base).read_text())
    tests = {tuple(t) for t in base["tests"]}
    if listing(which):
        return 1
    limit = math.ceil(3 * base["seconds"])
    print(f"{len(want)} mutants, limit {limit} s", flush=True)
    code = subprocess.run(["timeout", "--signal=INT", "--kill-after=10m", "270m", "cargo", "mutants", "--test-tool", "nextest", *selection(which),
                           "--timeout", str(limit), "--build-timeout", "1500", "-j", "2", "--output", out,
                           "--features", ",".join(PLAN["features"]), *(f"--cargo-arg={a}" for a in SELECT),
                           "--", STOP, *leave_out(PLAN["skip"])]).returncode
    root, rows = outcomes(out)
    bad, seen, spent = ["no unmutated run"], set(), collections.Counter()

    def seconds(o):
        return {p["phase"]: round(p["duration"]) for p in o["phase_results"]}

    for r in rows:
        if r["scenario"] == "Baseline":
            log = (root / r["log_path"]).read_text(encoding="utf-8", errors="replace")
            ran = {(t, n) for s, t, n in next_tests(log) if s in PASSED}
            print(f"unmutated: {r['summary']}, {len(ran)} passed, not in both runs {sorted(ran ^ tests)[:20]}, {seconds(r)}")
            if r["summary"] == "Success" and ran == tests:
                bad.remove("no unmutated run")
            continue
        name = r["scenario"]["Mutant"]["name"]
        seen.add(name)
        was = want[name]
        old_root = next(pathlib.Path(recorded).glob(f"*-{was['shard']}-default")) / "mutants.out"
        old = next(o for o in json.loads((old_root / "outcomes.json").read_text())["outcomes"]
                   if o["scenario"] != "Baseline" and o["scenario"]["Mutant"]["name"] == name)
        before = cargo_tests((old_root / old["log_path"]).read_text(encoding="utf-8", errors="replace"))
        now = next_tests((root / r["log_path"]).read_text(encoding="utf-8", errors="replace"))
        expect, got, first, why = judge(old["summary"], r["summary"], before, now, tests)
        if old["summary"] != was["was"]:
            why.append(f"recorded as {old['summary']}, the plan says {was['was']}")
        if not stopped(r):
            why.append("test phase without the stop")
        for side, o in (("recorded", old), ("now", r)):
            for p, s in seconds(o).items():
                spent[f"{side} {p}"] += s
        bad += why
        print(f"ROW {'BAD ' + '; '.join(why) if why else 'ok'} | {name} | {expect} -> {got} | first failed {first}, then "
              f"{before.get(first, 'not run') if first else '-'} | {seconds(old)} -> {seconds(r)}")
    print("missing:", sorted(set(want) - seen), "| exit", code, "| mutant seconds", dict(spent), "| bad", len(bad))
    return 0 if seen == set(want) and not bad and code in (0, 2, 3) else 1


if __name__ == "__main__":
    os.environ["CARGO_TERM_COLOR"] = "never"
    sys.exit({"smoke": smoke, "baseline": baseline, "list": listing, "run": group}[sys.argv[1]](*sys.argv[2:]))
