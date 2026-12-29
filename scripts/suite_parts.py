#!/usr/bin/env python3
"""Run the whole test suite in parts, and check that the parts are the whole.

`cargo test` over every target at opt-level 0 no longer fits in one job. Each part runs the
targets of one bucket; the buckets are made as the ones of the coverage map are
(scripts/mutants_select_groups.py `buckets`), from the times in scripts/suite-times.tsv. A target
the table does not know counts with the median and still runs. The doctests are an entry of
the list like any other, with a command of their own: cargo takes no `--doc` beside other targets.

  run      one part: the targets of its bucket, chosen from `cargo metadata`, built once and run
           one after the other as cargo runs them; writes which ran, with how many tests. The
           file is written anew after each target, so a part that was cut says so
  join     the expected list comes from a build of the same commit with no target named, so
           cargo chooses, and from each binary's own `--list`: not from the parts, nor from the
           code that made the buckets. Red when a target is in no part or in two, a part is
           missing, empty or was cut, a target failed or ran another number of tests than its
           binary lists, a part ran a target cargo does not run, or nothing was compared
  ignored  the same for the ignored tests: the expected list is the table of
           scripts/run_ignored.py, the parts are what its `--ran` wrote

The line coverage of the library and the tests/ targets is cut the same way:

  coverage-run   one part: its targets are built once with coverage at the profile `ci-test` and run
                 as processes of their own on one thread each, some at a time (scripts/mutants_covmap.py
                 says why); writes the instrumented and the executed lines of every file per target
  coverage-join  the expected list comes from `cargo metadata`, the buckets from the files in tests/;
                 red as `join` is, for a part of another profile and for a target without a
                 line whose file has no cfg that says why; writes the line list
                 scripts/line_coverage_ratchet.py reads: a line counts once, however many
                 targets hold it, and is covered when one of them executed it

  python3 scripts/suite_parts.py run --features parallel --part 1 --of 2 --out part.json
  python3 scripts/suite_parts.py join --features parallel --parts parts/
  python3 scripts/suite_parts.py ignored --parts parts/
  python3 scripts/suite_parts.py coverage-run --part 1 --of 3 --out part.json
  python3 scripts/suite_parts.py coverage-join --parts parts/ --out coverage-lines.txt
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ansi  # noqa: E402
import line_coverage_ratchet as lc  # noqa: E402
import mutants_covmap as cm  # noqa: E402
import mutants_select_groups as sg  # noqa: E402
import run_ignored as ri  # noqa: E402

REPO = HERE.parent
TIMES = HERE / "suite-times.tsv"
LIB, DOC = cm.LIB, "__doc__"
# s: what a target costs beside its tests, its link (3.5 min of build for 592 targets). Two thirds
# of the targets test for less than a second; without this they would all fall into one bucket
LINK = 0.35
RESULT_RE = re.compile(r"^test result: \w+\. (\d+) passed; (\d+) failed; (\d+) ignored; (\d+) measured; (\d+) filtered out", re.M)
FLAG = {"test": "--test", "example": "--example", "bin": "--bin", "bench": "--bench"}


def label_of(target: dict) -> str:
    """The entry of a cargo target: tests by their name, the library as `__lib__`, others with their kind."""
    kind = target["kind"][0]
    if kind == "test":
        return target["name"]
    return f"{kind}/{target['name']}" if kind in FLAG else LIB


def args_of(label: str) -> list[str]:
    if label == LIB:
        return ["--lib"]
    kind, _, name = label.rpartition("/")
    return [FLAG[kind or "test"], name]


def feature_args(features: str) -> list[str]:
    return ["--features", features] if features else []


def enabled(table: dict[str, list[str]], features: str) -> set[str]:
    """The features that are on: the default ones, the ones asked for and all they turn on."""
    on: set[str] = set()
    todo = ["default", *(f for f in features.split(",") if f)]
    while todo:
        f = todo.pop()
        if f not in on:
            on.add(f)
            todo += table.get(f, [])
    return on


def root_package() -> dict:
    """The root package as `cargo metadata` has it."""
    out = subprocess.run(["cargo", "metadata", "--no-deps", "--format-version", "1"], cwd=REPO, check=True,
                         stdout=subprocess.PIPE, encoding="utf-8").stdout
    meta = json.loads(out)
    return next(p for p in meta["packages"] if Path(p["manifest_path"]).parent == REPO)


def metadata_targets(features: str) -> list[str]:
    """Every entry `cargo test` has at the root package with these features."""
    package = root_package()
    on = enabled(package["features"], features)
    labels = [label_of(t) for t in package["targets"]
              if t["test"] and set(t.get("required-features") or []) <= on]
    return labels + ([DOC] if any(t["doctest"] for t in package["targets"]) else [])


def bucket(union: list[str], times: dict[str, float], part: int, of: int) -> list[str]:
    known = sorted(times[t] for t in union if t in times)
    middle = known[len(known) // 2] if known else 0.0
    buckets = sg.buckets(union, {t: times.get(t, middle) + LINK for t in union}, of)
    return buckets[part - 1] if part <= len(buckets) else []


def build(features: str, labels: list[str] | None) -> dict[str, str]:
    """Build the test executables, of `labels` or, with None, of what cargo chooses; label to path."""
    named = [] if labels is None else [a for t in labels for a in args_of(t)]
    r = subprocess.run(["cargo", "test", "--no-run", "--message-format=json", *feature_args(features), *named],
                       cwd=REPO, stdout=subprocess.PIPE, encoding="utf-8")
    if r.returncode != 0:
        raise SystemExit(f"error: the build failed (exit {r.returncode})")
    exes: dict[str, str] = {}
    for line in r.stdout.splitlines():
        if not line.startswith("{"):
            continue
        msg = json.loads(line)
        if msg.get("reason") == "compiler-artifact" and msg.get("executable") and msg["profile"]["test"]:
            exes[label_of(msg["target"])] = msg["executable"]
    return exes


def command(label: str, exes: dict[str, str], features: str) -> list[str]:
    return ["cargo", "test", "--doc", *feature_args(features), "--"] if label == DOC else [exes[label]]


def run_entry(cmd: list[str]) -> tuple[int, str]:
    """Run one entry and show its output as it comes; the exit code and the output."""
    p = subprocess.Popen(cmd, cwd=REPO, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, encoding="utf-8",
                         errors="replace")
    lines = []
    for line in p.stdout:
        sys.stdout.write(line)
        lines.append(line)
    sys.stdout.flush()
    return p.wait(), ansi.strip("".join(lines))


def counts(output: str, label: str) -> dict[str, int] | None:
    """The numbers of the `test result:` line. rustdoc may print more than one, for the doctests it
    compiles together and the others; a test binary prints one, at the end."""
    found = [[int(n) for n in m] for m in RESULT_RE.findall(output)]
    if not found:
        return None
    row = [sum(c) for c in zip(*found)] if label == DOC else found[-1]
    return dict(zip(("passed", "failed", "ignored", "measured", "filtered"), row))


def listed(cmd: list[str]) -> tuple[int, int]:
    """How many tests an entry holds, and how many of them are ignored, by its own `--list`."""
    out = []
    for extra in ([], ["--ignored"]):
        r = subprocess.run([*cmd, "--list", *extra], cwd=REPO, stdout=subprocess.PIPE, encoding="utf-8")
        if r.returncode != 0:
            raise SystemExit(f"error: {' '.join(cmd)} --list failed (exit {r.returncode})")
        out.append(sum(1 for line in ansi.strip(r.stdout).splitlines() if line.endswith(": test")))
    return out[0], out[1]


def commit() -> str:
    return subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, check=True, stdout=subprocess.PIPE,
                          encoding="utf-8").stdout.strip()


def run_part(features: str, part: int, of: int, out: Path, clock=time.monotonic) -> int:
    union = metadata_targets(features)
    times = cm.read_times(TIMES.read_text(encoding="utf-8"))
    mine = bucket(union, times, part, of)
    print(f"part {part} of {of}, features '{features or 'default'}': {len(mine)} of {len(union)} targets, "
          f"{sum(t in times for t in mine)} with a measured time", flush=True)
    record = {"kind": "suite", "features": features, "part": part, "of": of, "commit": commit(),
              "complete": False, "targets": {}, "lines": {}}

    def save() -> None:
        out.write_text(json.dumps(record, indent=1), encoding="utf-8")

    save()
    exes = build(features, [t for t in mine if t != DOC])
    bad: list[str] = []
    for label in mine:
        if label != DOC and label not in exes:
            bad.append(f"{label}: the build gave no executable")
            continue
        print(f"\n===== {label}", flush=True)
        start = clock()
        rc, output = run_entry(command(label, exes, features))
        got = counts(output, label)
        record["targets"][label] = {"rc": rc, "seconds": round(clock() - start, 1), **(got or {})}
        save()
        if rc != 0 or got is None:
            bad.append(f"{label}: exit {rc}" + ("" if got else ", no `test result:` line"))
    record["complete"] = len(record["targets"]) == len(mine)
    save()
    passed = sum(t.get("passed", 0) for t in record["targets"].values())
    if not passed:
        bad.append("no test passed in this part")
    for b in bad:
        print(f"::error::{b}")
    print(f"part {part} of {of}, features '{features or 'default'}': {len(record['targets'])} of {len(mine)} "
          f"targets ran, {passed} tests passed, {len(bad)} problem(s)")
    return 1 if bad else 0


def coverage_part(part: int, of: int, out: Path, jobs: int, clock=time.monotonic) -> int:
    union = cm.list_targets(REPO, [])
    times = cm.read_times(TIMES.read_text(encoding="utf-8"))
    # the longest first: started last, one would run alone at the end
    mine = sorted(bucket(union, times, part, of), key=lambda t: (-times.get(t, 0.0), t))
    print(f"coverage part {part} of {of}, profile {cm.PROFILE}: {len(mine)} of {len(union)} targets, "
          f"{jobs} at a time", flush=True)
    record = {"kind": "coverage", "features": "", "part": part, "of": of, "commit": commit(),
              "profile": cm.PROFILE, "complete": False, "targets": {}, "lines": {}}

    def save() -> None:
        # in one step: a job cut while it writes leaves the file as it was
        whole = out.with_name(out.name + ".new")
        whole.write_text(json.dumps(record), encoding="utf-8")
        whole.replace(out)

    save()
    bad: list[str] = []
    if mine:
        start = clock()
        try:
            env = {**os.environ, **cm.coverage_env(REPO)}
            exes = cm.build_instrumented(mine, "", REPO, env)
            on = enabled(root_package()["features"], "")
            tools = {n: cm.llvm_tool(n) for n in ("llvm-profdata", "llvm-cov")}
        except RuntimeError as e:
            print(f"::error::{e}")
            return 1
        print(f"built in {clock() - start:.0f} s", flush=True)

        def one(target: str) -> tuple[dict, float]:
            begun = clock()
            # a file cut out by its own cfg leaves a binary without code of the crate, which llvm-cov
            # refuses. That is read in the source and in the binary's list, never from the refusal
            if cfg := cm.left_out(cm.source_of(target, REPO), on):
                if held := listed([exes[target]])[0]:
                    raise RuntimeError(f"its {cfg} is off, yet the binary lists {held} test(s)")
                return {"no_code": cfg, "lines": {}, "hits": {}}, clock() - begun
            profiles = REPO / "target" / "coverage-profiles"
            got = cm.run_serial(target, exes[target], profiles, REPO, env, tools)
            if not got["lines"]:
                # tests that read files or ask the machine run no line of the crate. An export that lost
                # its lines looks the same, so the tests and their own source have to show that they ran
                own, lost = cm.own_lines(target, exes[target], profiles, REPO, tools)
                if lost:
                    raise RuntimeError(f"the export lost the lines of {len(lost)} file(s), {lost[0]} among them")
                if not (got["passed"] and own):
                    raise RuntimeError(f"no line of the crate, {got['passed']} test(s) passed, {own} line(s) of its own source ran")
                got["outside"] = {"passed": got["passed"], "own_lines": own}
            return got, clock() - begun

        with ThreadPoolExecutor(jobs) as pool:
            running = {pool.submit(one, t): t for t in mine}
            for done in as_completed(running):
                target = running[done]
                try:
                    got, seconds = done.result()
                except (RuntimeError, subprocess.CalledProcessError) as e:
                    bad.append(f"{target}: {e}")
                    print(f"{target}: FAILED", flush=True)
                    continue
                record["targets"][target] = {"seconds": round(seconds, 1), "line_sets": {
                    f: [r, got["hits"].get(f, "")] for f, r in got["lines"].items()}}
                for why in ("no_code", "outside"):
                    if why in got:
                        record["targets"][target][why] = got[why]
                save()
                print(f"{target}: " + (f"no code in this feature set, {got['no_code']}" if "no_code" in got
                                       else f"{seconds:.1f} s" + (", no line of the crate" if "outside" in got else "")), flush=True)
    else:
        bad.append("no target is in this part")
    record["complete"] = True
    save()
    for b in bad:
        print(f"::error::{b}")
    print(f"coverage part {part} of {of}: {len(record['targets'])} of {len(mine)} targets measured, {len(bad)} problem(s)")
    return 1 if bad else 0


def read_parts(directory: Path, kind: str, features: str | None = None) -> list[tuple[str, dict]]:
    """The parts of one suite among the files below `directory`, by name."""
    found = [(str(p.relative_to(directory)), json.loads(p.read_text(encoding="utf-8")))
             for p in sorted(directory.rglob("*.json"))]
    return [(n, d) for n, d in found if d["kind"] == kind and (features is None or d["features"] == features)]


def compare(parts: list[tuple[str, dict]], union: list[str], here: str) -> list[str]:
    """Why these parts are not the whole `union` (nothing if they are)."""
    problems = []
    if not union:
        problems.append("the expected list is empty: nothing was compared")
    if not parts:
        problems.append("no part was found")
    for name, d in parts:
        if d["commit"] != here:
            problems.append(f"{name}: made from commit {d['commit']}, not {here}")
        if not d["targets"]:
            problems.append(f"{name}: an empty part")
        if not d["complete"]:
            problems.append(f"{name}: the part was cut after {len(d['targets'])} entries")
    try:
        sg.merge([d for _, d in parts], union)
    except sg.MapError as e:
        problems.append(str(e))
    ran = {t for _, d in parts for t in d["targets"]}
    problems += [f"{t}: has no result in any part" for t in sorted(set(union) - ran)]
    problems += [f"{t}: ran, but is not in the expected list" for t in sorted(ran - set(union))]
    return problems


def finish(what: str, problems: list[str], parts: list, compared: int) -> int:
    for p in problems:
        print(f"::error::{what}: {p}")
    print(f"{what}: {len(parts)} part(s), {compared} compared, {len(problems)} problem(s)")
    return 1 if problems else 0


def join_suite(features: str, directory: Path) -> int:
    exes = build(features, None)
    expected = {label: listed(command(label, exes, features)) for label in [*exes, DOC]}
    parts = read_parts(directory, "suite", features)
    problems = compare(parts, list(expected), commit())
    if not sum(total - ignored for total, ignored in expected.values()):
        problems.append("the expected list holds no test that runs")
    for name, d in parts:
        for label, got in d["targets"].items():
            if got["rc"] != 0:
                problems.append(f"{label}: failed (exit {got['rc']}) in {name}")
            if label not in expected:
                continue
            ran = (got.get("passed", 0) + got.get("failed", 0) + got.get("ignored", 0), got.get("ignored", 0))
            if ran != expected[label]:
                problems.append(f"{label}: reported {ran[0]} tests, {ran[1]} ignored; its binary lists "
                                f"{expected[label][0]}, {expected[label][1]} ignored")
    return finish(f"suite, features '{features or 'default'}'", problems, parts, len(expected))


def join_ignored(directory: Path) -> int:
    entries, _ = ri.collect_table()
    manual = [e for e in entries if e["category"] == ri.CAT_MANUAL]
    union = [f"{e['binary']}::{e['name']}" for e in entries if e["category"] != ri.CAT_MANUAL]
    parts = read_parts(directory, "ignored")
    problems = compare(parts, union, commit())
    problems += [f"{name}: the run ended red" for name, d in parts if d["rc"] != 0]
    print(f"ignored tests: {len(entries)} in the table, {len(manual)} of them `manual:` and not run")
    return finish("ignored tests", problems, parts, len(union))


def join_coverage(directory: Path, out: Path) -> int:
    expected = [t for t in metadata_targets("") if t != DOC]
    parts = read_parts(directory, "coverage", "")
    problems = compare(parts, expected, commit())
    problems += [f"{name}: measured at the profile {d['profile']}, not {cm.PROFILE}"
                 for name, d in parts if d["profile"] != cm.PROFILE]
    seen: dict[str, set[int]] = {}
    hit: dict[str, set[int]] = {}
    for _, d in parts:
        for got in d["targets"].values():
            for f, (instrumented, executed) in got["line_sets"].items():
                seen.setdefault(f, set()).update(cm.from_ranges(instrumented))
                hit.setdefault(f, set()).update(cm.from_ranges(executed))
    if not any(hit.values()):
        problems.append("no line was executed: nothing was measured")
    # a target without lines has to say why, and one that says so has none
    cut, outside = {}, {}
    for t, got in sorted((t, got) for _, d in parts for t, got in d["targets"].items()):
        proof = got.get("outside", {})
        if got["line_sets"]:
            if "no_code" in got or "outside" in got:
                problems.append(f"{t}: is said to have no line of the crate, yet has lines")
        elif got.get("no_code"):
            cut[t] = got["no_code"]
        elif proof.get("passed", 0) > 0 and proof.get("own_lines", 0) > 0:
            outside[t] = proof
        else:
            problems.append(f"{t}: has no line of the crate, and neither a cfg nor its own run explains it")
    for t, cfg in cut.items():
        print(f"{t}: no code in this feature set, {cfg}")
    for t, proof in outside.items():
        print(f"{t}: runs no line of the crate, {proof['passed']} test(s) passed, {proof['own_lines']} line(s) of its own source ran")
    print(f"targets without a line of the crate: {len(cut)} cut out by their cfg, {len(outside)} whose tests run none")
    if not problems:
        # the names of the table of cargo llvm-cov, which leaves src/ out
        rows = {f.removeprefix("src/"): (len(seen[f]), len(seen[f] - hit[f])) for f in seen if seen[f]}
        rows["TOTAL"] = (sum(n for n, _ in rows.values()), sum(m for _, m in rows.values()))
        out.write_text(lc.baseline_text(rows, (lc.LINES, cm.PROFILE)), encoding="utf-8", newline="\n")
        print(f"{out}: {len(rows) - 1} files, {rows['TOTAL'][0]} lines, {lc.pct(*rows['TOTAL']):.2f}% covered")
    return finish("line coverage", problems, parts, len(expected))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="run one part")
    r.add_argument("--features", default="")
    r.add_argument("--part", type=int, required=True)
    r.add_argument("--of", type=int, required=True)
    r.add_argument("--out", type=Path, required=True)
    j = sub.add_parser("join", help="check the parts of one feature set against the commit")
    j.add_argument("--features", default="")
    j.add_argument("--parts", type=Path, required=True)
    i = sub.add_parser("ignored", help="check the parts of the ignored tests against their table")
    i.add_argument("--parts", type=Path, required=True)
    c = sub.add_parser("coverage-run", help="measure the line coverage of one part")
    c.add_argument("--part", type=int, required=True)
    c.add_argument("--of", type=int, required=True)
    c.add_argument("--jobs", type=int, default=4, help="processes at a time")
    c.add_argument("--out", type=Path, required=True)
    cj = sub.add_parser("coverage-join", help="check the parts of the line coverage and write the line list")
    cj.add_argument("--parts", type=Path, required=True)
    cj.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    if args.cmd in ("run", "coverage-run") and not 1 <= args.part <= args.of:
        ap.error(f"--part {args.part} is not one of {args.of}")
    if args.cmd == "run":
        return run_part(args.features, args.part, args.of, args.out)
    if args.cmd == "coverage-run":
        return coverage_part(args.part, args.of, args.out, args.jobs)
    if args.cmd == "coverage-join":
        return join_coverage(args.parts, args.out)
    if args.cmd == "join":
        return join_suite(args.features, args.parts)
    return join_ignored(args.parts)


if __name__ == "__main__":
    sys.exit(main())
