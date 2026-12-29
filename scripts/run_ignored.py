#!/usr/bin/env python3
"""Run the `#[ignore]`d tests and check each one against what its reason claims.

`#[ignore]` carries two incompatible meanings in this repository, and the reason
string is what tells them apart:

| reason prefix                                     | meaning                        | expected |
|---------------------------------------------------|--------------------------------|----------|
| `runtime:` / `runtime only:`                      | passes, but too slow for CI    | **pass** |
| `src gap:` / `src bug:` / `the red is correct` / `known defect` | does not pass yet (a target) | **fail** |
| `manual:`                                         | passes, but longer than the job | listed, not run |
| anything else                                     | not yet triaged                | reported |

So a single `--ignored` run cannot be read as "green or red": a `runtime:` test
that fails is a regression, while a `src gap:` test that *passes* is the reversal
condition its doc comment asks about — the gap has been closed and the twin
convention now needs the two attributes flipped. This script separates the two
and reports them differently:

* `runtime:` fails            → `::error` and a non-zero exit (the job goes red)
* `src gap:` passes           → `::notice` and a prominent summary section, exit 0
* `src gap:` fails            → as documented, nothing to do
* `manual:`                   → listed and skipped (`--skip`): run it by hand, it must pass
* anything else               → listed with its outcome, no verdict
* table/run mismatch          → `::warning` (the expectation table has drifted)
* a run that checked nothing  → `::error`: an empty table, an axis that built no
  test binary, a binary that crashed before its `test result:` line, or a
  `runtime:` test that did not run

The expectation table is derived from the source at run time rather than stored
in a file, so it cannot drift on its own; what can drift is this parser's view of
the source, which is why a test that runs without a table entry (or an entry with
no run) is reported rather than ignored.

A test target with `required-features` (read from `cargo metadata`, e.g. the
`mpm2d` targets) is built on an axis of its own with exactly those features; a
target that holds ignored tests and is built by no axis fails the run (before this,
no lane built a feature-gated target, so its ignored tests ran nowhere).

Only the targets the table names are built, not every test target of the package. So the
table has to hold every `#[ignore]` there is: one it has no entry for (behind another
attribute on the same line, in a `cfg_attr`, in a macro) fails the run by file and line.

The feature sets come from `scripts/preflight.sh` (`NATIVE`) instead of being
written out here: regenerating anything with a feature set that is one feature
away from preflight's has cost this repository a 126-line public-API deletion.

usage:
  scripts/run_ignored.py           # derive the table, build, run, report
  scripts/run_ignored.py --list    # print the table only (no build, no run)
  scripts/run_ignored.py --binary T --test NAME ...  # these tests of T alone, in this order
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent

RUNTIME_PREFIXES = ("runtime:", "runtime only:")
EXPECTED_RED_PREFIXES = ("src gap:", "src bug:", "the red is correct", "known defect")
MANUAL_PREFIXES = ("manual:",)

# A reason may give one test its own time limit with the words `budget <N> s`
# (`src gap: ...; budget 4800 s`), for a test longer than TEST_TIMEOUT that still
# has to run weekly. The budget replaces TEST_TIMEOUT for that test only. It is
# parsed strictly: any other spelling after `budget`, zero, or more than
# MAX_BUDGET is an error of the run, never a quiet fall-back to the default.
BUDGET_RE = re.compile(r"\bbudget\b")
BUDGET_EXACT_RE = re.compile(r"\bbudget ([1-9][0-9]*) s\b")
MAX_BUDGET = 3 * 3600  # s: half of GitHub's 6 h job limit, so a job keeps room for its build

from ansi import strip as strip_escapes  # noqa: E402  (libtest colours its words with --color always)

CAT_RUNTIME = "runtime"
CAT_EXPECTED_RED = "expected-red"
CAT_UNTRIAGED = "untriaged"
CAT_MANUAL = "manual"

FN_RE = re.compile(r"^\s*(?:pub(?:\([^)]*\))?\s+)?(?:const\s+)?(?:async\s+)?(?:unsafe\s+)?(?:extern\s+\"[^\"]*\"\s+)?fn\s+([A-Za-z_][A-Za-z0-9_]*)")
RESULT_RE = re.compile(r"^test\s+(\S+)\s+\.\.\.\s+(ok|FAILED|ignored)\s*$")
SUMMARY_RE = re.compile(r"^test result:\s+(\w+)\.\s+(\d+) passed;\s+(\d+) failed;")


# ---------------------------------------------------------------- source table


def _scan_attribute(text: str, start: int) -> tuple[str, int] | None:
    """Return (attribute source, index just past it) for the `#[...]` at `start`.

    Brackets inside string literals are skipped, so a reason containing `]` does
    not truncate the attribute.
    """
    open_at = text.find("[", start)
    if open_at < 0:
        return None
    depth = 0
    in_str = False
    esc = False
    i = open_at
    while i < len(text):
        c = text[i]
        if in_str:
            if esc:
                esc = False
            elif c == "\\":
                esc = True
            elif c == '"':
                in_str = False
        elif c == '"':
            in_str = True
        elif c == "[":
            depth += 1
        elif c == "]":
            depth -= 1
            if depth == 0:
                return text[start : i + 1], i + 1
        i += 1
    return None


def _unescape(s: str) -> str:
    """Decode the escapes a Rust string literal may carry.

    A backslash before a newline continues the literal and eats the indentation
    of the next line, which is how the longer reasons in this repository wrap.
    """
    simple = {"n": "\n", "t": "\t", "r": "\r", '"': '"', "\\": "\\", "'": "'", "0": "\0"}
    out: list[str] = []
    i = 0
    while i < len(s):
        if s[i] != "\\":
            out.append(s[i])
            i += 1
            continue
        nxt = s[i + 1] if i + 1 < len(s) else ""
        if nxt == "\n":
            i += 2
            while i < len(s) and s[i] in " \t":
                i += 1
            continue
        if nxt in simple:
            out.append(simple[nxt])
            i += 2
            continue
        i += 1  # unknown escape: drop the backslash, keep going
    return "".join(out)


def _reason_of(attr: str) -> str:
    """Pull the reason literal out of `#[ignore = "..."]`; `""` if there is none."""
    q = attr.find('"')
    if q < 0:
        return ""
    i = q + 1
    esc = False
    while i < len(attr):
        c = attr[i]
        if esc:
            esc = False
        elif c == "\\":
            esc = True
        elif c == '"':
            return _unescape(attr[q + 1 : i])
        i += 1
    return ""


def classify(reason: str) -> str:
    low = reason.strip().lower()
    if low.startswith(RUNTIME_PREFIXES):
        return CAT_RUNTIME
    if low.startswith(EXPECTED_RED_PREFIXES):
        return CAT_EXPECTED_RED
    if low.startswith(MANUAL_PREFIXES):
        return CAT_MANUAL
    return CAT_UNTRIAGED


def budget_of(reason: str) -> int | None:
    """The `budget <N> s` of a reason in seconds, or None when the reason names no
    budget. Raises ValueError when it names one in any other form, twice, as 0, or
    above MAX_BUDGET."""
    named = BUDGET_RE.findall(reason)
    if not named:
        return None
    exact = BUDGET_EXACT_RE.findall(reason)
    if len(named) != 1 or len(exact) != 1:
        raise ValueError(f"budget must be written once as `budget <N> s` (N a whole number of seconds): {reason!r}")
    n = int(exact[0])
    if n > MAX_BUDGET:
        raise ValueError(f"budget {n} s is over the {MAX_BUDGET} s maximum: {reason!r}")
    return n


def _binary_of(path: Path) -> str:
    """The cargo test target a file's tests end up in."""
    rel = path.relative_to(REPO)
    if rel.parts[0] == "tests":
        return rel.stem
    return "<lib>"


COMMENT_OR_LITERAL_RE = re.compile(
    r'''//[^\n]*|/\*.*?\*/|b?r(?P<h>#*)".*?"(?P=h)|b?"(?:\\.|[^"\\])*"|\x27(?:\\.|[^\\\x27])\x27''', re.S)
ANY_IGNORE_RE = re.compile(r"#\[\s*ignore\b|\bcfg_attr\s*\([^\]]*\bignore\b")


def unread_ignores(entries: list[dict]) -> list[str]:
    """Where an ignore attribute stands that has no entry in the table: behind another attribute
    on its line, in a `cfg_attr`, or in a macro with no `fn` after it. Only the targets of the
    table are built, so such a test would run nowhere and nothing would say so."""
    read = {(Path(e["file"]).as_posix(), e["line"]) for e in entries}
    out: list[str] = []
    for path in sorted(REPO.glob("tests/**/*.rs")) + sorted(REPO.glob("src/**/*.rs")):
        text = path.read_text(encoding="utf-8")
        # comments and literals blanked, positions kept
        code = COMMENT_OR_LITERAL_RE.sub(lambda m: re.sub(r"[^\n]", " ", m.group(0)), text)
        for m in ANY_IGNORE_RE.finditer(code):
            where = (path.relative_to(REPO).as_posix(), code.count("\n", 0, m.start()) + 1)
            if where not in read:
                out.append(f"{where[0]}:{where[1]}")
    return out


def select(entries: list[dict], binary: list[str], skip_binary: list[str], tests: list[str]) -> list[dict]:
    """The entries one job answers for."""
    if binary and skip_binary:
        raise SystemExit("--binary and --skip-binary do not go together")
    if tests and len(binary) != 1:
        raise SystemExit("--test names tests of one target: give exactly one --binary with it")
    if len(set(tests)) != len(tests):
        raise SystemExit(f"--test names a test twice: {tests}")
    if binary:
        entries = [e for e in entries if e["binary"] in binary]
    elif skip_binary:
        entries = [e for e in entries if e["binary"] not in skip_binary]
    if tests:
        by_name = {e["name"]: e for e in entries}
        if unknown := [t for t in tests if t not in by_name]:
            raise SystemExit(f"`{binary[0]}` has no ignored test named {unknown}")
        entries = [by_name[t] for t in tests]
    return entries


PATH_RE = re.compile(r'(?m)^[ \t]*#\[\s*path\s*=\s*"([^"]+)"\s*\]')


def taken_into_the_lib() -> set[str]:
    """The files of tests/ that a `#[path = "..."]` in src/ compiles into the library's tests as well."""
    found = set()
    for path in sorted(REPO.glob("src/**/*.rs")):
        for m in PATH_RE.finditer(path.read_text(encoding="utf-8")):
            file = Path(os.path.normpath(path.parent / m.group(1)))
            if file.is_relative_to(REPO / "tests") and file.is_file():
                found.add(str(file.relative_to(REPO)))
    return found


def collect_table() -> tuple[list[dict], list[str]]:
    """Derive the expectation table from every `#[ignore]` attribute in the tree. A test in a file that
    src/ takes in by `#[path]` exists twice, in its own target and in the library's binary: two entries."""
    entries: list[dict] = []
    notes: list[str] = []
    files = sorted(REPO.glob("tests/**/*.rs")) + sorted(REPO.glob("src/**/*.rs"))
    for path in files:
        text = path.read_text(encoding="utf-8")
        for m in re.finditer(r"(?m)^[ \t]*#\[\s*ignore\b", text):
            hash_at = text.index("#", m.start())
            scanned = _scan_attribute(text, hash_at)
            if scanned is None:
                notes.append(f"{path.relative_to(REPO)}: unterminated #[ignore] attribute")
                continue
            attr, after = scanned
            line = text.count("\n", 0, hash_at) + 1
            name = None
            for tail in text[after:].splitlines():
                stripped = tail.strip()
                if not stripped or stripped.startswith(("#[", "#![", "//", "/*", "*")):
                    continue
                fn = FN_RE.match(tail)
                name = fn.group(1) if fn else None
                break
            if name is None:
                notes.append(
                    f"{path.relative_to(REPO)}:{line}: #[ignore] with no `fn` after it"
                )
                continue
            reason = _reason_of(attr)
            try:
                budget, budget_error = budget_of(reason), None
            except ValueError as err:
                budget, budget_error = None, str(err)
            entries.append(
                {
                    "file": str(path.relative_to(REPO)),
                    "line": line,
                    "binary": _binary_of(path),
                    "name": name,
                    "reason": reason,
                    "category": classify(reason),
                    "budget": budget,
                    "budget_error": budget_error,
                }
            )
    twice = taken_into_the_lib()
    entries += [dict(e, binary="<lib>") for e in entries if e["file"] in twice]
    seen: dict[tuple[str, str], dict] = {}
    for e in entries:
        key = (e["binary"], e["name"])
        if key in seen:
            notes.append(
                f"ambiguous: {e['binary']} has two ignored tests named `{e['name']}` "
                f"({seen[key]['file']}:{seen[key]['line']} and {e['file']}:{e['line']}); "
                "outcomes for it cannot be attributed"
            )
        seen[key] = e
    return entries, notes


# ------------------------------------------------------------------- execution


def _run(cmd: list[str], **kw) -> subprocess.CompletedProcess:
    print(f"$ {' '.join(cmd)}", flush=True)
    return subprocess.run(cmd, cwd=REPO, text=True, **kw)


def native_features() -> str:
    """The `NATIVE` feature set preflight uses, read from preflight.sh."""
    src = (REPO / "scripts" / "preflight.sh").read_text(encoding="utf-8")
    m = re.search(r"(?m)^NATIVE='([^']*)'", src)
    if not m:
        raise SystemExit("scripts/preflight.sh no longer defines NATIVE; refusing to guess")
    return m.group(1)


def required_features() -> dict[str, list[str]]:
    """Each test target of this package and its `required-features` (from `cargo metadata`)."""
    proc = _run(["cargo", "metadata", "--no-deps", "--format-version", "1"], stdout=subprocess.PIPE)
    if proc.returncode != 0:
        raise SystemExit(f"cargo metadata exited {proc.returncode}")
    manifest = str((REPO / "Cargo.toml").resolve())
    out: dict[str, list[str]] = {}
    for pkg in json.loads(proc.stdout).get("packages", []):
        if str(Path(pkg.get("manifest_path", "")).resolve()) != manifest:
            continue
        for t in pkg.get("targets", []):
            if "test" in t.get("kind", []):
                out[t["name"]] = list(t.get("required-features", []))
    if not out:
        raise SystemExit("cargo metadata listed no test target of this package; refusing to guess")
    return out


CFG_FEATURE_RE = re.compile(r'cfg\(\s*feature\s*=\s*"([^"]+)"\s*\)')


def source_gates(features: dict[str, list[str]]) -> dict[str, list[str]]:
    """Each test target's features as its source gates them: every `cfg(feature = "...")` in
    `tests/<target>.rs` (a `#![cfg(...)]` on the file, a `#[cfg(...)]` on a `mod`), added to its
    `required-features`. A target whose tests compile only under a feature its manifest entry
    does not name builds empty on the default axis; this puts it on an axis with the feature.
    Only names the package declares are taken (`cfg(feature = "x")` of an undeclared `x` is
    never true and would fail the build), and not those the default build already has on."""
    declared, default = package_features()
    out = {t: list(f) for t, f in features.items()}
    for t in out:
        path = REPO / "tests" / f"{t}.rs"
        if not path.is_file():
            continue
        found = set(CFG_FEATURE_RE.findall(path.read_text(encoding="utf-8")))
        extra = (found & declared) - default
        if extra:
            out[t] = sorted(set(out[t]) | extra)
    return out


def package_features() -> tuple[set[str], set[str]]:
    """The feature names `Cargo.toml` declares under `[features]`, and those `default` turns on
    (its direct list; a default that enables another feature through it names that one too)."""
    text = (REPO / "Cargo.toml").read_text(encoding="utf-8")
    m = re.search(r"(?ms)^\[features\]\s*$(.*?)(?=^\[)", text)
    if not m:
        raise SystemExit("Cargo.toml has no [features] table; refusing to guess")
    table = m.group(1)
    declared = set(re.findall(r'(?m)^([A-Za-z0-9_-]+)\s*=', table))
    d = re.search(r'(?m)^default\s*=\s*\[([^\]]*)\]', table)
    default = set(re.findall(r'"([^"]+)"', d.group(1))) if d else set()
    return declared, default


def feature_axes(binaries: list[str], features: dict[str, list[str]]) -> list[tuple[str, list[str]]]:
    """One axis per distinct `required-features` set among `binaries` that have one: the
    targets built with exactly those features."""
    groups: dict[tuple[str, ...], list[str]] = {}
    for b in sorted(set(binaries)):
        f = tuple(sorted(features.get(b, [])))
        if f:
            groups.setdefault(f, []).append(b)
    return [
        (f"--features {','.join(f)} ({', '.join(ts)})",
         ["--features", ",".join(f), *[a for t in ts for a in ("--test", t)]])
        for f, ts in groups.items()
    ]


def build_binaries(extra: list[str]) -> list[tuple[str, str]]:
    """`cargo test --no-run` and return the (target name, executable) pairs."""
    cmd = ["cargo", "test", "--release", "--no-run", "--message-format=json", *extra]
    proc = _run(cmd, stdout=subprocess.PIPE)
    if proc.returncode != 0:
        raise SystemExit(f"build failed: {' '.join(cmd)} exited {proc.returncode}")
    out: list[tuple[str, str]] = []
    for raw in proc.stdout.splitlines():
        if not raw.startswith("{"):
            continue
        try:
            msg = json.loads(raw)
        except json.JSONDecodeError:
            continue
        if msg.get("reason") != "compiler-artifact" or not msg.get("executable"):
            continue
        if not msg.get("profile", {}).get("test"):
            continue
        target = msg.get("target", {})
        kinds = target.get("kind", [])
        if any(k in ("bench", "example", "custom-build") for k in kinds):
            continue
        label = target.get("name", "?") if "test" in kinds else "<lib>"
        out.append((label, msg["executable"]))
    return out


def parse_outcomes(output: str) -> dict[str, str]:
    """`{test name: "ok" | "FAILED"}` from a libtest run's output."""
    outcomes: dict[str, str] = {}
    for raw in strip_escapes(output).splitlines():
        m = RESULT_RE.match(raw.strip())
        if m and m.group(2) != "ignored":
            outcomes[m.group(1).split("::")[-1]] = m.group(2)
    return outcomes


def crashed(returncode: int, output: str) -> bool:
    """Whether a test binary stopped before reporting: libtest exits 0 (all
    passed) or 101 (some failed) after its `test result:` line; anything else,
    or no such line, is a crash (signal, abort, killed) and the tests after the
    crashing one never ran."""
    reported = any(SUMMARY_RE.match(line.strip()) for line in strip_escapes(output).splitlines())
    return returncode not in (0, 101) or not reported


# Each ignored test runs in a process of its own and is killed after this many
# seconds, reported by name. Until 2026-12-09 the limit was per binary, so a
# binary holding two slow `runtime:` tests (analytic_fluid_sdf_body: two of about
# 20 min) was killed in its second test whatever either test cost (weekly run
# 47581953812). Override with RUN_IGNORED_TEST_TIMEOUT (seconds).
TEST_TIMEOUT = int(os.environ.get("RUN_IGNORED_TEST_TIMEOUT", "1800"))
TIMED_OUT = -1000  # exit code run_one returns for a test it killed


def list_ignored(exe: str) -> list[str]:
    """The full names of the ignored tests of one binary (`--list --ignored`)."""
    proc = _run([exe, "--list", "--ignored", "--format", "terse"], stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT)
    if proc.returncode != 0:
        raise SystemExit(f"{exe} --list --ignored exited {proc.returncode}: {proc.stdout[-500:]}")
    names = []
    for raw in strip_escapes(proc.stdout).splitlines():
        line = raw.strip()
        if line.endswith(": test"):
            names.append(line[: -len(": test")])
    return names


def run_one(exe: str, name: str, timeout: int) -> tuple[str, int]:
    """Run the one ignored test `name` of `exe`; return its output and exit code
    (TIMED_OUT, with the output before the kill, when it ran past `timeout`)."""
    cmd = [exe, "--ignored", "--exact", name, "--test-threads=1"]
    try:
        proc = _run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=timeout)
        return proc.stdout, proc.returncode
    except subprocess.TimeoutExpired as e:
        partial = e.stdout or ""
        return (partial if isinstance(partial, str) else partial.decode("utf-8", "replace")), TIMED_OUT


def run_binary(
    label: str, exe: str, skip: list[str], timeout: int | None = None,
    budgets: dict[str, int] | None = None, only: list[str] | None = None,
) -> tuple[dict[str, str], str, list[str]]:
    """Run the ignored tests of one binary, each in its own process; return the
    outcomes, the joined output and the problems (a test killed at its limit, or
    one that stopped before its report). The limit is the test's own budget from
    `budgets` (short name to seconds) if it has one, else `timeout`, else
    TEST_TIMEOUT. A killed test has no outcome: it is a problem of the run, never
    read as the red a `src gap:` reason expects.

    `skip` names the `manual:` tests of this binary: they are neither run nor
    counted as missing. The names come from the binary itself (`--list --ignored`),
    so a test the table does not know still runs and is reported as drift. `only`, if
    given, names the tests to run, in this order; the caller finds the ones that did not.
    """
    limit = TEST_TIMEOUT if timeout is None else timeout
    outcomes: dict[str, str] = {}
    logs: list[str] = []
    problems: list[str] = []
    names = list_ignored(exe)
    if only:
        rank = {t: k for k, t in enumerate(only)}
        names = sorted((f for f in names if f.split("::")[-1] in rank), key=lambda f: rank[f.split("::")[-1]])
    for full in names:
        name = full.split("::")[-1]
        if name in skip:
            continue
        own = (budgets or {}).get(name)
        this = limit if own is None else own
        out, rc = run_one(exe, full, this)
        logs.append(out)
        got = parse_outcomes(out)
        if rc == TIMED_OUT:
            # whatever it printed before the kill is not its outcome
            got.pop(name, None)
            kind = "its budget" if own is not None else "the limit"
            problems.append(f"`{label}::{full}` ran past {this} s ({kind}) and was killed")
        outcomes.update(got)
        if rc != TIMED_OUT and (crashed(rc, out) or name not in got):
            problems.append(f"`{label}::{full}` stopped before reporting (exit {rc})")
    print(f"  [{label}] {len(outcomes)} ignored test(s) ran", flush=True)
    return outcomes, "".join(logs), problems


# ---------------------------------------------------------------------- report


def emit(lines: list[str]) -> None:
    """Print the report, and also append it to the step summary when in CI.

    A copy goes to `target/ignored-report.md` (inside the already-ignored build
    directory, so it does not show up in `git status`) for the weekly run to
    upload: the classification is half of what this job produces, and a step
    summary is not something a later run can diff against.
    """
    body = "\n".join(lines) + "\n"
    sys.stdout.write(body)
    out = REPO / "target" / "ignored-report.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(body, encoding="utf-8")
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        with open(summary, "a", encoding="utf-8") as fh:
            fh.write(body)


def table_markdown(entries: list[dict]) -> list[str]:
    order = {CAT_RUNTIME: 0, CAT_EXPECTED_RED: 1, CAT_MANUAL: 2, CAT_UNTRIAGED: 3}
    lines = ["| category | test | where | reason (first 110 chars) |", "|---|---|---|---|"]
    for e in sorted(entries, key=lambda e: (order[e["category"]], e["file"], e["line"])):
        reason = e["reason"].replace("\n", " ").replace("|", "\\|")
        if len(reason) > 110:
            reason = reason[:107] + "..."
        lines.append(
            f"| `{e['category']}` | `{e['name']}` | `{e['file']}:{e['line']}` | {reason or '_(no reason)_'} |"
        )
    return lines


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--list", action="store_true", help="print the derived table and stop")
    ap.add_argument("--binary", action="append", default=[], metavar="TARGET",
                    help="run only these test targets (their table entries alone are checked)")
    ap.add_argument("--skip-binary", action="append", default=[], metavar="TARGET",
                    help="leave these test targets out (and their table entries): another job runs them")
    ap.add_argument("--test", action="append", default=[], metavar="NAME",
                    help="with one --binary: run only these of its ignored tests, in this order (another job runs the rest)")
    ap.add_argument("--ran", type=Path, metavar="FILE", help="write which tests ran, for scripts/suite_parts.py ignored")
    return ap


def write_ran(path: Path, ran: list[str], rc: int) -> None:
    """Which ignored tests this run ran, for the check that the jobs together ran every one
    (scripts/suite_parts.py ignored). A run that was cut never gets here and leaves no file."""
    head = _run(["git", "rev-parse", "HEAD"], stdout=subprocess.PIPE).stdout.strip()
    path.write_text(json.dumps({"kind": "ignored", "commit": head, "complete": True, "rc": rc,
                                "targets": {n: {} for n in sorted(ran)}, "lines": {}}, indent=1), encoding="utf-8")


def main() -> int:
    # Test names and reasons carry non-ASCII (θ, ≤); the Windows runner's
    # console encoding is cp1252, which cannot print them
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8")
        except (AttributeError, ValueError):
            pass
    args = parser().parse_args()
    entries, notes = collect_table()
    unread = [] if args.list else unread_ignores(entries)
    entries = select(entries, args.binary, args.skip_binary, args.test)
    counts = {c: sum(1 for e in entries if e["category"] == c) for c in (CAT_RUNTIME, CAT_EXPECTED_RED, CAT_MANUAL, CAT_UNTRIAGED)}

    header = [
        "## `#[ignore]`d tests",
        "",
        f"{len(entries)} ignored test(s): "
        f"**{counts[CAT_RUNTIME]}** `runtime:` (must pass) / "
        f"**{counts[CAT_EXPECTED_RED]}** `src gap:` family (expected to fail) / "
        f"**{counts[CAT_MANUAL]}** `manual:` (longer than this job; listed, not run) / "
        f"**{counts[CAT_UNTRIAGED]}** untriaged (reported, no verdict)",
        "",
        *table_markdown(entries),
    ]
    if args.list:
        # stdout only: the run below owns the step summary, and writing the
        # table twice would put it in there twice.
        sys.stdout.write("\n".join(header) + "\n")
        for n in notes:
            print(f"note: {n}")
        return 0

    features = source_gates(required_features())
    gated = feature_axes([e["binary"] for e in entries], features)
    # the lib and the test targets of the table by name: a build of every test target took over
    # an hour, for a tenth of them. A target cargo does not know (a file that is only a module
    # of others) stays out of the command and is reported below as built by no axis; one with
    # required features would be refused here and has its own axis
    plain = sorted({e["binary"] for e in entries} & {t for t, f in features.items() if not f})
    axes = [("default features", ["--lib", *[a for t in plain for a in ("--test", t)]]), (f"--lib --features {native_features()}", ["--lib", "--features", native_features()]), *gated]
    if args.binary:
        # the test targets alone, those without required features on the default axis (the lib
        # axis has none of them), the others with their own features
        plain = [t for t in args.binary if not features.get(t)]
        axes = ([("default features", [a for t in plain for a in ("--test", t)])] if plain else []) + feature_axes(args.binary, features)

    # a run that checked nothing is a failure, not a quiet pass
    broken: list[str] = []
    if not entries:
        broken.append("no `#[ignore]` test was found in the source (the table is empty)")
    for where in unread:
        broken.append(f"an ignore attribute with no entry in the table (write `#[ignore = \"...\"]` on a line of its own): {where}")
    for e in entries:
        if e.get("budget_error"):
            broken.append(f"`{e['name']}` ({e['file']}:{e['line']}): {e['budget_error']}")

    outcomes: dict[tuple[str, str], str] = {}
    logs: dict[str, str] = {}
    listed = 0
    ran: set[str] = set()
    built: set[str] = set()
    for axis_label, extra in axes:
        print(f"\n===== axis: {axis_label}", flush=True)
        binaries = [(label, exe) for label, exe in build_binaries(extra)
                    if label not in args.skip_binary and (not args.binary or label in args.binary)
                    and not (axis_label == "default features" and features.get(label))]
        if not binaries:
            broken.append(f"axis `{axis_label}`: the build produced no test binary")
        built.update(label for label, _ in binaries)
        for label, exe in binaries:
            skip = [e["name"] for e in entries if e["category"] == CAT_MANUAL and e["binary"] == label]
            budgets = {e["name"]: e["budget"] for e in entries
                       if e["binary"] == label and e.get("budget") is not None}
            got, log, problems = run_binary(label, exe, skip, budgets=budgets, only=args.test)
            listed += len(got) + sum(1 for p in problems if "ran past" in p or "stopped before" in p)
            for p in problems:
                broken.append(f"axis `{axis_label}`: {p}")
            for name, verdict in got.items():
                outcomes[(label, name)] = verdict
                ran.add(f"{label}::{name}")
                logs[f"{label}::{name}"] = log
    for b in sorted({e["binary"] for e in entries} - built):
        need = features.get(b, [])
        broken.append(
            f"target `{b}` holds ignored tests and no axis built it"
            + (f" (required features: {', '.join(need)})" if need else "")
        )
    if listed == 0:
        broken.append("no binary listed an ignored test (`--list --ignored` gave 0 names): nothing was run")

    errors: list[dict] = []
    inversions: list[dict] = []
    as_documented: list[dict] = []
    untriaged: list[dict] = []
    manual: list[dict] = []
    missing: list[dict] = []

    for e in entries:
        verdict = outcomes.pop((e["binary"], e["name"]), None)
        row = dict(e, verdict=verdict)
        if e["category"] == CAT_MANUAL:
            # Skipped on purpose above; a verdict here would mean `--skip` failed.
            (manual if verdict is None else errors).append(row)
        elif verdict is None:
            missing.append(row)
            # every table entry that is not `manual:` must have run under some axis: a lane
            # that compiles a test out (a cfg, a feature, a rename) compares nothing for it
            broken.append(
                f"{e['category']} test did not run under any axis: `{e['name']}` ({e['file']}:{e['line']})"
            )
        elif e["category"] == CAT_RUNTIME:
            (as_documented if verdict == "ok" else errors).append(row)
        elif e["category"] == CAT_EXPECTED_RED:
            (inversions if verdict == "ok" else as_documented).append(row)
        else:
            untriaged.append(row)

    report = list(header)

    if inversions:
        report += [
            "",
            "## ⚠️ reversal condition met — an expected-red test now passes",
            "",
            "These carry a `src gap:` / `src bug:` / `the red is correct` reason, which says"
            " they cannot pass yet. They pass. Read each one's doc comment: it states what to"
            " flip (usually: drop the `#[ignore]` here and put `#[ignore = \"superseded\"]` on"
            " its non-ignored twin, in the same diff).",
            "",
            "| test | where | reason |",
            "|---|---|---|",
        ]
        for r in inversions:
            reason = r["reason"].replace("\n", " ").replace("|", "\\|")
            report.append(f"| `{r['name']}` | `{r['file']}:{r['line']}` | {reason} |")
            print(f"::notice file={r['file']},line={r['line']}::reversal condition met: {r['name']} passes although its reason says it cannot")

    if errors:
        report += [
            "",
            "## ❌ a `runtime:` test failed",
            "",
            "A `runtime:` reason says the test passes and is only ignored for cost. These"
            " failed, so either the claim was wrong or something regressed.",
            "",
            "| test | where | reason |",
            "|---|---|---|",
        ]
        for r in errors:
            reason = r["reason"].replace("\n", " ").replace("|", "\\|")
            report.append(f"| `{r['name']}` | `{r['file']}:{r['line']}` | {reason} |")
            print(f"::error file={r['file']},line={r['line']}::runtime-only ignored test failed: {r['name']}")
        report += ["", "<details><summary>failure output</summary>", "", "```"]
        for r in errors:
            log = logs.get(f"{r['binary']}::{r['name']}", "")
            report += [line for line in log.splitlines() if r["name"] in line or line.startswith(("thread ", "assertion", "  left", "  right", "test result:"))][:40]
        report += ["```", "", "</details>"]

    if manual:
        report += ["", "### manual (longer than this job — skipped here, must pass when run by hand with `--exact`)", "", "| test | where | reason |", "|---|---|---|"]
        for r in sorted(manual, key=lambda r: r["file"]):
            reason = r["reason"].replace("\n", " ").replace("|", "\\|")
            report.append(f"| `{r['name']}` | `{r['file']}:{r['line']}` | {reason} |")

    if untriaged:
        report += ["", "### untriaged reasons (no verdict, listed for the backlog)", "", "| test | outcome | reason |", "|---|---|---|"]
        for r in sorted(untriaged, key=lambda r: r["file"]):
            reason = r["reason"].replace("\n", " ").replace("|", "\\|")
            report.append(f"| `{r['name']}` | {r['verdict']} | {reason} |")

    if as_documented:
        report += ["", f"### as documented ({len(as_documented)})", ""]
        for r in sorted(as_documented, key=lambda r: r["file"]):
            report.append(f"- `{r['name']}` — {r['verdict']} ({r['category']})")

    drift = list(notes)
    for r in missing:
        drift.append(
            f"in the table but did not run: `{r['name']}` ({r['file']}:{r['line']}) — "
            "feature-gated, renamed, or this parser mis-read the source"
        )
    for (binary, name), verdict in sorted(outcomes.items()):
        drift.append(f"ran but has no table entry: `{name}` in `{binary}` ({verdict})")
    if drift:
        report += ["", "### ⚠️ table drift", ""]
        for d in drift:
            report.append(f"- {d}")
            print(f"::warning::{d}")

    if broken:
        report += ["", "## ❌ the run did not check what it should", ""]
        for b in broken:
            report.append(f"- {b}")
            print(f"::error::{b}")

    emit(report)
    rc = 1 if errors or broken else 0
    if args.ran:
        write_ran(args.ran, sorted(ran), rc)
    return rc


if __name__ == "__main__":
    sys.exit(main())
