#!/usr/bin/env python3
"""Apply one hand-written mutation to a source file, run a cargo test filter, restore the file.

A probe answers one question: does this test filter see this mutation. The answer is a
result only when the run compared something, so the exit code keeps the cases apart:

  0  killed: the filter ran at least one test and at least one failed
  2  survived: the filter ran at least one test and all passed
  3  unviable: the mutated tree did not build (no `test result` line, cargo exited non-zero)
  4  compared nothing: no test ran (the filter matched no test, or every result line
     reads 0 passed and 0 failed); never read as killed or survived
  5  bad mutation: the text to replace is absent or occurs more than once
  8  killed by another failure: with `--expect TEXT`, a test failed but the run's output
     does not carry TEXT (the test's own assertion message), so the kill is not the
     oracle's; never read as killed
  9  killed by the time bound: with `--timeout S`, the mutated run did not finish within S
     seconds (its whole process group is stopped); the mutation turned a bounded test into
     one that does not end, which is how a removed loop bound shows. The bound is the
     caller's: a few times the base run's time. A base run past the bound is exit 6

With `--base`, the unmutated tree is run first with the same filter and must pass with at
least one test (otherwise exit 4 or 6: a failing base proves nothing about the mutation).
The source file is restored byte for byte in every case, and the restore is checked by
SHA-256 (exit 7 when it does not match).

  python3 scripts/mutant_probe.py --file src/math.rs \\
      --from 'if r >= self.d {' --to 'if r > self.d {' --base \\
      -- --locked --profile ci-test --lib math::tests::word_divisor

Author: Moroya Sakamoto
"""
from __future__ import annotations

import argparse
import hashlib
import re
import os
import signal
import subprocess
import sys
from pathlib import Path
from typing import Callable

KILLED, SURVIVED, UNVIABLE, NOTHING, BAD_MUTATION, BASE_FAILED, NOT_RESTORED = 0, 2, 3, 4, 5, 6, 7
OTHER_FAILURE = 8
TIMED_OUT = 9
# the runner's exit code for a run stopped at the time bound (no process exits with it)
TIMEOUT_RC = -1_000_000

RESULT = re.compile(r"^test result: \w+\. (\d+) passed; (\d+) failed;", re.MULTILINE)

Runner = Callable[[list[str]], tuple[int, str]]


def cargo_test(args: list[str], timeout: float | None = None) -> tuple[int, str]:
    """Run `cargo test <args>`; return the exit code and stdout + stderr. Past `timeout`
    seconds the run's process group (cargo and the test binaries it started) is stopped and
    the code is `TIMEOUT_RC`."""
    return run_bounded(["cargo", "test", *args], timeout)


def run_bounded(cmd: list[str], timeout: float | None) -> tuple[int, str]:
    """Run `cmd` in a process group of its own; stop the whole tree past `timeout` s.

    POSIX: a new session, then SIGKILL to its process group. Windows has no process
    groups to signal (`os.killpg` does not exist there): the run gets a new process group
    and `taskkill /T /F` stops the run and every process it started."""
    windows = os.name == "nt"
    extra = ({"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP} if windows
             else {"start_new_session": True})
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                         text=True, **extra)
    try:
        out, _ = p.communicate(timeout=timeout)
        return p.returncode, out
    except subprocess.TimeoutExpired:
        if windows:
            subprocess.run(["taskkill", "/T", "/F", "/PID", str(p.pid)],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
        else:
            os.killpg(p.pid, signal.SIGKILL)
        out, _ = p.communicate()
        return TIMEOUT_RC, (out or "") + f"\nstopped at the time bound of {timeout} s\n"


def counts(output: str) -> tuple[int, int, int]:
    """(result lines, passed, failed) summed over every `test result` line of a run."""
    lines = RESULT.findall(output)
    return len(lines), sum(int(p) for p, _ in lines), sum(int(f) for _, f in lines)


def classify(rc: int, output: str, expect: str | None = None) -> tuple[int, str]:
    """The exit code and a one-line reading of one run of the mutated tree. With `expect`, a
    failure counts as a kill only when the output carries that text."""
    if rc == TIMEOUT_RC:
        return TIMED_OUT, "no end within the time bound"
    n, passed, failed = counts(output)
    if n == 0:
        if rc == 0:
            return NOTHING, "no test result line"
        return UNVIABLE, f"no test result line, cargo exit {rc}"
    if passed + failed == 0:
        return NOTHING, f"{n} result line(s), 0 tests ran"
    if failed > 0:
        if expect is not None:
            hit = next((ln.strip() for ln in output.splitlines() if expect in ln), None)
            if hit is None:
                return OTHER_FAILURE, f"{failed} failed, {passed} passed, without {expect!r}"
            return KILLED, f"{failed} failed, {passed} passed, on: {hit}"
        return KILLED, f"{failed} failed, {passed} passed"
    return SURVIVED, f"{passed} passed"


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def probe(path: Path, old: str, new: str, args: list[str], base: bool, run: Runner = cargo_test,
          expect: str | None = None) -> tuple[int, str]:
    """Run the probe; the file at `path` is the same bytes afterwards in every case."""
    original = path.read_bytes()
    text = original.decode("utf-8")
    if old == new:
        return BAD_MUTATION, "the replacement equals the text it replaces"
    found = text.count(old)
    if found != 1:
        return BAD_MUTATION, f"the text to replace occurs {found} times (needs exactly 1)"
    if base:
        rc, out = run(args)
        code, why = classify(rc, out)
        if code == TIMED_OUT:
            return BASE_FAILED, f"base did not pass: {why}"
        if code == NOTHING:
            return NOTHING, f"base: {why}"
        if code != SURVIVED:
            return BASE_FAILED, f"base did not pass: {why}"
    try:
        path.write_bytes(text.replace(old, new).encode("utf-8"))
        rc, out = run(args)
    finally:
        path.write_bytes(original)
    if sha(path.read_bytes()) != sha(original):
        return NOT_RESTORED, f"{path} differs from the original after the restore"
    return classify(rc, out, expect)


NAMES = {KILLED: "killed", SURVIVED: "survived", UNVIABLE: "unviable", NOTHING: "compared nothing",
         BAD_MUTATION: "bad mutation", BASE_FAILED: "base failed", NOT_RESTORED: "not restored",
         OTHER_FAILURE: "killed by another failure", TIMED_OUT: "killed by the time bound"}


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--file", required=True, type=Path)
    ap.add_argument("--from", dest="old", required=True)
    ap.add_argument("--to", dest="new", required=True)
    ap.add_argument("--base", action="store_true", help="run the unmutated tree first; it must pass")
    ap.add_argument("--expect", metavar="TEXT",
                    help="count a kill only if the output carries TEXT (the oracle's own message)")
    ap.add_argument("--timeout", type=float, metavar="S",
                    help="stop a run after S seconds; a mutated run stopped so is exit 9")
    ap.add_argument("cargo_args", nargs=argparse.REMAINDER, help="after --: the cargo test arguments")
    a = ap.parse_args(argv)
    args = a.cargo_args[1:] if a.cargo_args[:1] == ["--"] else a.cargo_args
    if a.expect is not None and not a.expect.strip():
        ap.error("--expect needs a non-empty text")
    if a.timeout is not None and not a.timeout > 0:
        ap.error("--timeout needs a positive number of seconds")
    run: Runner = cargo_test
    if a.timeout is not None:
        bound = a.timeout
        run = lambda args: cargo_test(args, bound)  # noqa: E731 (the runner takes the arguments only)
    code, why = probe(a.file, a.old, a.new, args, a.base, run=run, expect=a.expect)
    print(f"PROBE|{NAMES[code]}|{why}")
    return code


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
