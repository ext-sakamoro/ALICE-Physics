#!/usr/bin/env python3
"""Build the coverage map the in-diff mutation run selects tests from (scripts/mutants_select_groups.py).

The map says, for each integration test target of the run's union, which source files it executes
and which files have instrumented code at all, and, for the whole map, the instrumented lines of each
file (a mutant on no instrumented line, such as a const item, is invisible to coverage). It is built with cargo-llvm-cov, one target at a
time, in K coverage jobs that run side by side:

  buckets  split the union targets into K jobs of about equal time (from a table of measured times)
  run      one job: for each target of its bucket, clean the profiles, run the target instrumented,
           and read the per-file summary; writes that bucket's part of the map. With --jobs N the bucket
           is built instrumented once and its targets run as separate processes, N at a time, each on one
           thread (--test-threads 1, RAYON_NUM_THREADS=1) with its own profile directory: the coverage
           counters are shared by the threads of one process, and a test binary running many threads costs
           over 12x its plain time instrumented against about 4.6x on one thread
  join     merge the parts into one map; a target in two parts, a union target in none, or a target
           whose own test run failed is an error (a lost job never shrinks the selection silently)
  targets  list the integration test targets (plus `__lib__`) a build with the given features compiles
  times    the plain (uninstrumented) test time of each target after one warm build: the per-mutant test
           cost the shards are sized with, measured on the runner the mutants run on

  python3 scripts/mutants_covmap.py buckets --union tests.txt --times times.tsv --k 8 --out buckets.json
  python3 scripts/mutants_covmap.py run --buckets buckets.json --bucket 3 --features parallel --out part-3.json
  python3 scripts/mutants_covmap.py join --union tests.txt --parts parts/ --out covmap.json

A target named `__lib__` stands for the library's unit tests (`--lib`).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ansi  # noqa: E402
import mutants_select_groups as sg  # noqa: E402
import mutants_in_diff_plan as mp  # noqa: E402

LIB = "__lib__"
# what cargo names as the kind of a library target: "lib", or the manifest's `crate-type`
LIB_KINDS = {"lib", "rlib", "dylib", "cdylib", "staticlib", "proc-macro"}
# the cargo profile everything here is built and run at, the one the mutants are tested at
PROFILE = "ci-test"
# cargo llvm-cov's default exclusion: test, example and bench sources are not mapped, nor test modules kept beside the
# source (`tests.rs`, `x_tests.rs`, `x-tests.rs`)
IGNORE_FILES = r"(^|/)((tests|examples|benches)/|(tests|[0-9a-zA-Z_-]+[_-]tests)\.rs$)"


def read_times(text: str) -> dict[str, float]:
    """A tab-separated table `target<TAB>seconds[<TAB>...]`; `#` lines and lines that do not parse are skipped."""
    out: dict[str, float] = {}
    for line in text.splitlines():
        if line.startswith("#"):
            continue
        cols = line.split("\t")
        if len(cols) >= 2:
            try:
                out[cols[0]] = float(cols[1])
            except ValueError:
                continue
    return out


to_ranges = sg.to_ranges
from_ranges = sg.from_ranges


PASSED_RE = re.compile(r"^test result: ok\. (\d+) passed;", re.M)


def files_of(lcov: str, root: str) -> dict:
    """The covered and the instrumented source files of one `cargo llvm-cov report --lcov` output, and the
    instrumented and the executed lines of each file (`lines` and `hits`, as ranges), with paths relative to `root` (files outside it
    are dropped). A line is instrumented when the report has a `DA:` record for it, covered when its count
    is above zero."""
    # Windows paths (a Path's str, llvm-cov's file names) use backslashes: compare in one form
    prefix = root.replace("\\", "/").rstrip("/") + "/"
    seen: dict[str, set[int]] = {}
    hit: dict[str, set[int]] = {}
    cur = None
    for line in lcov.splitlines():
        if line.startswith("SF:"):
            name = line[3:].strip().replace("\\", "/")
            cur = name[len(prefix):] if name.startswith(prefix) else None
            if cur is not None:
                seen.setdefault(cur, set())
        elif line.startswith("DA:") and cur is not None:
            num, _, count = line[3:].partition(",")
            seen[cur].add(int(num))
            if int(count.split(",")[0]) > 0:
                hit.setdefault(cur, set()).add(int(num))
    instrumented = sorted(f for f, ls in seen.items() if ls)
    return {"covered": sorted(hit), "instrumented": instrumented,
            "lines": {f: to_ranges(seen[f]) for f in instrumented},
            "hits": {f: to_ranges(hit[f]) for f in sorted(hit)}}


CFG_TOKEN_RE = re.compile(r'\s*(?:(?P<word>[A-Za-z_][A-Za-z0-9_]*)|(?P<text>"[^"]*")|(?P<mark>[(),=]))')
FILE_CFG_RE = re.compile(r"^#!\[\s*cfg\s*\(", re.M)


def cfg_value(text: str, on: set[str]) -> bool | None:
    """The value of a cfg predicate with the features `on` in a test build; None when it asks for
    anything but features and `test`, unless the rest decides it. ValueError for a text that is no predicate."""
    tokens, at = [], 0
    text = text.rstrip()
    while at < len(text):
        m = CFG_TOKEN_RE.match(text, at)
        if not m:
            raise ValueError(f"no cfg predicate: {text!r}")
        tokens.append(m.group(m.lastgroup))
        at = m.end()

    def take(want: str | None = None) -> str:
        if not tokens or (want is not None and tokens[0] != want):
            raise ValueError(f"no cfg predicate: {text!r}")
        return tokens.pop(0)

    def one() -> bool | None:
        word = take()
        if tokens and tokens[0] == "=":
            take("=")
            value = take()
            return value.strip('"') in on if word == "feature" else None
        if tokens and tokens[0] == "(":
            take("(")
            parts = []
            while tokens and tokens[0] != ")":
                parts.append(one())
                if tokens and tokens[0] == ",":
                    take(",")
            take(")")
            if word == "not" and len(parts) == 1:
                return None if parts[0] is None else not parts[0]
            if word in ("all", "any"):
                decides = word == "any"
                return decides if decides in parts else None if None in parts else not decides
            raise ValueError(f"no cfg predicate: {text!r}")
        return True if word == "test" else None

    value = one()
    if tokens:
        raise ValueError(f"no cfg predicate: {text!r}")
    return value


def left_out(source: str, on: set[str]) -> str | None:
    """The `#![cfg(...)]` that takes the whole file out of a build with the features `on`, or None."""
    for m in FILE_CFG_RE.finditer(source):
        depth, end = 1, m.end()
        while depth and end < len(source):
            depth += {"(": 1, ")": -1}.get(source[end], 0)
            end += 1
        predicate = source[m.end():end - 1]
        if cfg_value(predicate, on) is False:
            return f"cfg({' '.join(predicate.split())})"
    return None


def source_of(target: str, root: Path) -> str:
    """The source file of a target of tests/ (the library has no file that could take all of it out)."""
    if target == LIB:
        return ""
    file = root / "tests" / f"{target}.rs"
    return (file if file.is_file() else root / "tests" / target / "main.rs").read_text(encoding="utf-8")


def tool(cmd: list[str], target: str) -> str:
    """The output of an llvm tool; its own words when it fails."""
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        tail = "\n".join(r.stderr.splitlines()[-20:])
        raise RuntimeError(f"target {target}: {Path(cmd[0]).name} {cmd[1]} failed (exit {r.returncode}):\n{tail}")
    return r.stdout


def target_args(target: str) -> list[str]:
    return ["--lib"] if target == LIB else ["--test", target]


def run_target(target: str, features: str, root: Path) -> dict:
    base = ["cargo", "llvm-cov"]
    feat = ["--features", features] if features else []
    subprocess.run(base + ["clean", "--profraw-only"], cwd=root, check=True, capture_output=True)
    test = subprocess.run(base + ["--no-report", "--locked", "--profile", PROFILE, *feat, *target_args(target)],
                          cwd=root, capture_output=True, text=True)
    if test.returncode != 0:
        tail = "\n".join((test.stdout + test.stderr).splitlines()[-20:])
        raise RuntimeError(f"target {target}: its instrumented test run failed (exit {test.returncode}):\n{tail}")
    report = subprocess.run(base + ["report", "--profile", PROFILE, "--lcov"],
                            cwd=root, check=True, capture_output=True, text=True)
    return files_of(report.stdout, str(root))


def coverage_env(root: Path) -> dict[str, str]:
    """The environment `cargo llvm-cov show-env` sets for an instrumented build (`export K=V` lines)."""
    out = subprocess.run(["cargo", "llvm-cov", "show-env", "--sh"], cwd=root, check=True, capture_output=True,
                         text=True).stdout
    env: dict[str, str] = {}
    for line in out.splitlines():
        parts = shlex.split(line)
        if len(parts) == 2 and parts[0] == "export" and "=" in parts[1]:
            k, _, v = parts[1].partition("=")
            env[k] = v
    if not env:
        raise RuntimeError("cargo llvm-cov show-env printed no variable")
    return env


def llvm_tool(name: str) -> str:
    """The path of an llvm tool of the active toolchain (`rustup component add llvm-tools`)."""
    sysroot = subprocess.run(["rustc", "--print", "sysroot"], check=True, capture_output=True, text=True).stdout.strip()
    host = next(line.split(":", 1)[1].strip()
                for line in subprocess.run(["rustc", "-vV"], check=True, capture_output=True, text=True).stdout.splitlines()
                if line.startswith("host:"))
    path = Path(sysroot) / "lib" / "rustlib" / host / "bin" / name
    if not path.is_file():
        raise RuntimeError(f"{path} is missing (rustup component add llvm-tools)")
    return str(path)


def build_instrumented(targets: list[str], features: str, root: Path, env: dict[str, str]) -> dict[str, str]:
    """Build the targets once with the coverage environment; the test executable of each target."""
    feat = ["--features", features] if features else []
    args = [a for t in targets for a in target_args(t)]
    r = subprocess.run(["cargo", "test", "--locked", "--no-run", "--profile", PROFILE, *feat, *args,
                        "--message-format=json"], cwd=root, env=env, capture_output=True, text=True)
    if r.returncode != 0:
        tail = "\n".join(r.stderr.splitlines()[-20:])
        raise RuntimeError(f"the instrumented build failed (exit {r.returncode}):\n{tail}")
    exes: dict[str, str] = {}
    for line in r.stdout.splitlines():
        try:
            msg = json.loads(line)
        except ValueError:
            continue
        exe, tgt = msg.get("executable"), msg.get("target") or {}
        if not exe:
            continue
        if "test" in tgt.get("kind", []):
            exes[tgt.get("name")] = exe
        elif LIB_KINDS & set(tgt.get("kind", [])) and (msg.get("profile") or {}).get("test"):
            exes[LIB] = exe
    missing = [t for t in targets if t not in exes]
    if missing:
        raise RuntimeError(f"the build gave no test executable for {missing[0]} ({len(missing)} missing)")
    return {t: exes[t] for t in targets}


def run_serial(target: str, exe: str, profiles: Path, root: Path, env: dict[str, str], tools: dict[str, str]) -> dict:
    """Run one target's executable on one thread with its own profile directory; its per-file summary."""
    own = profiles / target
    if own.exists():
        for f in own.iterdir():
            f.unlink()
    own.mkdir(parents=True, exist_ok=True)
    run_env = {**env, "LLVM_PROFILE_FILE": str(own / "%p-%m.profraw"), "RAYON_NUM_THREADS": "1"}
    test = subprocess.run([exe, "--test-threads", "1"], cwd=root, env=run_env, capture_output=True, text=True)
    if test.returncode != 0:
        tail = "\n".join((test.stdout + test.stderr).splitlines()[-20:])
        raise RuntimeError(f"target {target}: its instrumented test run failed (exit {test.returncode}):\n{tail}")
    raws = sorted(str(f) for f in own.glob("*.profraw"))
    if not raws:
        raise RuntimeError(f"target {target}: the run wrote no profile")
    merged = own / "merged.profdata"
    tool([tools["llvm-profdata"], "merge", "-sparse", *raws, "-o", str(merged)], target)
    # the same files cargo llvm-cov report leaves out by default (the test, example and bench sources)
    got = files_of(tool([tools["llvm-cov"], "export", "-format=lcov", "-instr-profile", str(merged),
                         f"-ignore-filename-regex={IGNORE_FILES}", exe], target), str(root))
    got["passed"] = sum(int(n) for n in PASSED_RE.findall(ansi.strip(test.stdout)))
    return got


def own_lines(target: str, exe: str, profiles: Path, root: Path, tools: dict[str, str]) -> tuple[int, list[str]]:
    """By the profile `run_serial` left, exported without the filter: how many lines of the target's own
    source in tests/ ran (above 0 when the measure works, also for tests that run no line of the crate),
    and the source files with lines that the filter should have kept (none for such tests)."""
    got = files_of(tool([tools["llvm-cov"], "export", "-format=lcov", "-instr-profile",
                         str(profiles / target / "merged.profdata"), exe], target), str(root))
    own = sum(len(from_ranges(r)) for f, r in got["hits"].items()
              if f in (f"tests/{target}.rs", f"tests/{target}/main.rs"))
    return own, [f for f in got["instrumented"] if not re.search(IGNORE_FILES, f)]


def run_parallel(targets: list[str], features: str, root: Path, jobs: int, profiles: Path) -> dict[str, dict]:
    """Every target of a bucket: one instrumented build, then the targets as separate one-thread processes."""
    env = {**os.environ, **coverage_env(root)}
    exes = build_instrumented(targets, features, root, env)
    tools = {n: llvm_tool(n) for n in ("llvm-profdata", "llvm-cov")}
    with ThreadPoolExecutor(jobs) as pool:
        futs = {t: pool.submit(run_serial, t, exes[t], profiles, root, env, tools) for t in targets}
        return {t: futs[t].result() for t in targets}


def list_targets(root: Path, features: list[str]) -> list[str]:
    """The test targets of tests/ (`a.rs`, `a/main.rs`) whose required features are all on and buildable on
    the host, sorted, then `__lib__`."""
    req = mp.required_features((root / "Cargo.toml").read_text(encoding="utf-8"))
    on = set(features) | {"std"}
    names = sorted(p.stem for p in (root / "tests").glob("*.rs"))
    names += sorted(d.name for d in (root / "tests").iterdir() if d.is_dir() and (d / "main.rs").is_file())
    keep = [n for n in sorted(set(names))
            if not any(f in mp.HOST_UNBUILDABLE for f in req.get(n, [])) and set(req.get(n, [])) <= on]
    return keep + [LIB]


def time_targets(targets: list[str], features: str, root: Path, clock=None) -> list[tuple[str, float, int]]:
    """Build every target once, then run each and time it; (target, seconds, exit code)."""
    import time
    clock = clock or time.monotonic
    feat = ["--features", features] if features else []
    build = subprocess.run(["cargo", "test", "--locked", "--no-run", "--profile", PROFILE, *feat, "--tests", "--lib"],
                           cwd=root, capture_output=True, text=True)
    if build.returncode != 0:
        tail = "\n".join((build.stdout + build.stderr).splitlines()[-20:])
        raise RuntimeError(f"the warm build failed (exit {build.returncode}):\n{tail}")
    out = []
    for t in targets:
        a = clock()
        r = subprocess.run(["cargo", "test", "--locked", "--profile", PROFILE, *feat, *target_args(t)],
                           cwd=root, capture_output=True, text=True)
        out.append((t, round(clock() - a, 1), r.returncode))
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("buckets")
    b.add_argument("--union", required=True)
    b.add_argument("--times", help="tab-separated measured times (target, seconds); missing targets count as the median")
    b.add_argument("--k", type=int, required=True)
    b.add_argument("--out", required=True)
    r = sub.add_parser("run")
    r.add_argument("--buckets", required=True)
    r.add_argument("--bucket", type=int, required=True)
    r.add_argument("--features", default="")
    r.add_argument("--root", default=str(HERE.parent))
    r.add_argument("--out", required=True)
    r.add_argument("--jobs", type=int, default=0,
                   help="run the targets as separate one-thread processes, this many at a time (0: one cargo llvm-cov per target)")
    r.add_argument("--profiles", help="directory of the per-target profiles with --jobs (default: <root>/target/covmap-profiles)")
    j = sub.add_parser("join")
    j.add_argument("--union", required=True)
    j.add_argument("--parts", required=True, help="directory of the parts (*.json)")
    j.add_argument("--out", required=True)
    tg = sub.add_parser("targets")
    tg.add_argument("--features", default="")
    tg.add_argument("--root", default=str(HERE.parent))
    tg.add_argument("--out", required=True)
    tm = sub.add_parser("times")
    tm.add_argument("--targets", required=True)
    tm.add_argument("--features", default="")
    tm.add_argument("--root", default=str(HERE.parent))
    tm.add_argument("--runner", default="", help="a line naming the runner class, written as a # comment")
    tm.add_argument("--out", required=True)
    args = ap.parse_args(argv)

    if args.cmd == "targets":
        ts = list_targets(Path(args.root), [f for f in args.features.split(",") if f])
        if len(ts) < 2:
            print("error: no integration test target", file=sys.stderr)
            return 1
        Path(args.out).write_text("\n".join(ts) + "\n", encoding="utf-8")
        print(f"note: {len(ts)} target(s) (with {LIB})", file=sys.stderr)
        return 0

    if args.cmd == "times":
        ts = Path(args.targets).read_text(encoding="utf-8").split()
        if not ts:
            print("error: no target to time", file=sys.stderr)
            return 1
        try:
            rows = time_targets(ts, args.features, Path(args.root))
        except RuntimeError as e:
            print(f"error: {e}", file=sys.stderr)
            return 1
        lines = ([f"# runner: {args.runner}"] if args.runner else []) + [f"# features: {args.features}"]
        lines += [f"{t}\t{s}\t{rc}" for t, s, rc in rows]
        Path(args.out).write_text("\n".join(lines) + "\n", encoding="utf-8")
        bad = [t for t, _, rc in rows if rc != 0]
        print(f"note: {len(rows)} target(s) timed, {sum(s for _, s, _ in rows):.0f} s in all, {len(bad)} failed", file=sys.stderr)
        if bad:
            print(f"error: {len(bad)} target(s) failed (first: {bad[0]}): the baseline of the mutation run fails too", file=sys.stderr)
            return 1
        return 0

    if args.cmd == "buckets":
        union = Path(args.union).read_text(encoding="utf-8").split()
        if not union:
            print("error: the union has no test target", file=sys.stderr)
            return 1
        times = read_times(Path(args.times).read_text(encoding="utf-8")) if args.times else {}
        bs = sg.buckets(union, times, args.k)
        Path(args.out).write_text(json.dumps({"buckets": bs}), encoding="utf-8")
        print(f"note: {len(union)} target(s) in {len(bs)} bucket(s); {sum(t in times for t in union)} with a measured time",
              file=sys.stderr)
        return 0

    if args.cmd == "run":
        bs = json.loads(Path(args.buckets).read_text(encoding="utf-8"))["buckets"]
        if not 0 <= args.bucket < len(bs):
            print(f"error: bucket {args.bucket} is not one of the {len(bs)} buckets", file=sys.stderr)
            return 1
        mine = bs[args.bucket]
        if not mine:
            print(f"error: bucket {args.bucket} is empty", file=sys.stderr)
            return 1
        part: dict[str, dict] = {}
        lines: dict[str, set[int]] = {}
        if args.jobs < 0:
            print(f"error: --jobs {args.jobs} is negative", file=sys.stderr)
            return 1
        try:
            if args.jobs:
                profiles = Path(args.profiles) if args.profiles else Path(args.root) / "target" / "covmap-profiles"
                results = run_parallel(mine, args.features, Path(args.root), args.jobs, profiles)
            else:
                results = {t: run_target(t, args.features, Path(args.root)) for t in mine}
        except RuntimeError as e:
            print(f"error: {e}", file=sys.stderr)
            return 1
        for t in mine:
            got = results[t]
            del got["hits"]  # the selection asks for files; scripts/suite_parts.py keeps the lines
            got.pop("passed", None)
            for f, r in got.pop("lines").items():
                lines.setdefault(f, set()).update(from_ranges(r))
            part[t] = got
            print(f"note: {t}: {len(got['covered'])} file(s) executed", file=sys.stderr)
        Path(args.out).write_text(json.dumps({"targets": part, "lines": {f: to_ranges(ls) for f, ls in sorted(lines.items())}}),
                                  encoding="utf-8")
        return 0

    union = Path(args.union).read_text(encoding="utf-8").split()
    parts = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(Path(args.parts).glob("*.json"))]
    try:
        merged = sg.merge(parts, union)
    except sg.MapError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    Path(args.out).write_text(json.dumps(merged), encoding="utf-8")
    print(f"note: {len(parts)} part(s), {len(merged['targets'])} target(s) mapped", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
