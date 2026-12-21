#!/usr/bin/env python3
"""Tests of scripts/mutant_probe.py: a run that compared nothing is never read as killed or
survived, and the source file comes back byte for byte.

Author: Moroya Sakamoto
"""
from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mutant_probe as mp  # noqa: E402

OK3 = "running 3 tests\ntest result: ok. 3 passed; 0 failed; 0 ignored; 0 measured; 9 filtered out\n"
FAIL1 = "test result: FAILED. 2 passed; 1 failed; 0 ignored; 0 measured; 9 filtered out\n"
ZERO = "running 0 tests\ntest result: ok. 0 passed; 0 failed; 0 ignored; 0 measured; 2882 filtered out\n"
ZERO_TWO_TARGETS = ZERO + ZERO
BUILD_ERR = "error[E0308]: mismatched types\nerror: could not compile\n"
SRC = "fn f(r: u64, d: u64) -> bool {\n    r >= d\n}\n"


class Scripted:
    """A fake cargo: returns the scripted (rc, output) in order and records the file it saw."""

    def __init__(self, path: Path, *runs: tuple[int, str]):
        self.path, self.runs, self.seen = path, list(runs), []

    def __call__(self, args: list[str]) -> tuple[int, str]:
        self.seen.append(self.path.read_text(encoding="utf-8"))
        return self.runs.pop(0)


class ProbeTest(unittest.TestCase):
    def setUp(self) -> None:
        self.dir = tempfile.TemporaryDirectory()
        self.path = Path(self.dir.name) / "m.rs"
        self.path.write_text(SRC, encoding="utf-8")

    def tearDown(self) -> None:
        self.dir.cleanup()

    def go(self, *runs: tuple[int, str], base: bool = False, old: str = "r >= d", new: str = "r > d"):
        fake = Scripted(self.path, *runs)
        code, why = mp.probe(self.path, old, new, ["--lib", "x"], base, fake)
        self.assertEqual(self.path.read_text(encoding="utf-8"), SRC, "the source is restored")
        return code, why, fake

    def test_a_filter_that_matches_no_test_compared_nothing(self):
        code, why, _ = self.go((0, ZERO))
        self.assertEqual(code, mp.NOTHING, why)

    def test_zero_tests_over_several_targets_is_still_nothing(self):
        self.assertEqual(self.go((0, ZERO_TWO_TARGETS))[0], mp.NOTHING)

    def test_no_result_line_with_exit_zero_is_nothing_not_survived(self):
        self.assertEqual(self.go((0, "Finished\n"))[0], mp.NOTHING)

    def test_a_base_that_runs_no_test_stops_before_the_mutation(self):
        code, why, fake = self.go((0, ZERO), base=True)
        self.assertEqual(code, mp.NOTHING, why)
        self.assertTrue(why.startswith("base"), why)
        self.assertEqual(fake.seen, [SRC], "the mutated tree was never run")

    def test_a_failing_test_kills(self):
        code, _, fake = self.go((101, FAIL1))
        self.assertEqual(code, mp.KILLED)
        self.assertEqual(fake.seen, [SRC.replace("r >= d", "r > d")], "the run saw the mutation")

    def test_all_passing_survives(self):
        self.assertEqual(self.go((0, OK3))[0], mp.SURVIVED)

    def test_a_build_error_is_unviable_not_killed(self):
        self.assertEqual(self.go((101, BUILD_ERR))[0], mp.UNVIABLE)

    def test_base_then_kill(self):
        code, _, fake = self.go((0, OK3), (101, FAIL1), base=True)
        self.assertEqual(code, mp.KILLED)
        self.assertEqual(len(fake.seen), 2)

    def test_a_failing_base_proves_nothing(self):
        self.assertEqual(self.go((101, FAIL1), base=True)[0], mp.BASE_FAILED)

    def test_text_absent_or_repeated_is_a_bad_mutation(self):
        self.assertEqual(self.go(old="r < d")[0], mp.BAD_MUTATION)
        self.path.write_text(SRC + SRC, encoding="utf-8")
        fake = Scripted(self.path)
        code, _ = mp.probe(self.path, "r >= d", "r > d", [], False, fake)
        self.assertEqual(code, mp.BAD_MUTATION)
        self.assertEqual(fake.seen, [])

    def test_expect_kills_only_on_the_oracle_message(self):
        oracle = "thread 'x' panicked at tests/a.rs:9:5:\nangular momentum residual over its bound: 3e0\n" + FAIL1
        other = "thread 'x' panicked at tests/a.rs:4:5:\nassertion `left == right` failed: frame 3\n" + FAIL1
        fake = Scripted(self.path, (101, oracle))
        code, why = mp.probe(self.path, "r >= d", "r > d", [], False, fake, expect="residual over its bound")
        self.assertEqual(code, mp.KILLED, why)
        self.assertIn("angular momentum residual over its bound", why)
        fake = Scripted(self.path, (101, other))
        code, why = mp.probe(self.path, "r >= d", "r > d", [], False, fake, expect="residual over its bound")
        self.assertEqual(code, mp.OTHER_FAILURE, why)
        self.assertEqual(self.path.read_text(encoding="utf-8"), SRC)

    def test_expect_does_not_turn_a_survivor_or_nothing_into_anything_else(self):
        fake = Scripted(self.path, (0, OK3))
        self.assertEqual(mp.probe(self.path, "r >= d", "r > d", [], False, fake, expect="x")[0], mp.SURVIVED)
        fake = Scripted(self.path, (0, ZERO))
        self.assertEqual(mp.probe(self.path, "r >= d", "r > d", [], False, fake, expect="x")[0], mp.NOTHING)

    def test_an_empty_expect_is_refused(self):
        with self.assertRaises(SystemExit):
            mp.main(["--file", str(self.path), "--from", "r >= d", "--to", "r > d", "--expect", " ", "--", "x"])
        self.assertEqual(self.path.read_text(encoding="utf-8"), SRC)

    def test_the_file_is_restored_when_the_runner_raises(self):
        def boom(args: list[str]) -> tuple[int, str]:
            raise OSError("cargo missing")
        with self.assertRaises(OSError):
            mp.probe(self.path, "r >= d", "r > d", [], False, boom)
        self.assertEqual(self.path.read_text(encoding="utf-8"), SRC)

    def test_a_mutated_run_stopped_at_the_time_bound_is_killed_by_it(self):
        code, why, _ = self.go((0, OK3), (mp.TIMEOUT_RC, "Running\n"), base=True)
        self.assertEqual(code, mp.TIMED_OUT, why)

    def test_a_base_run_stopped_at_the_time_bound_proves_nothing(self):
        code, why, _ = self.go((mp.TIMEOUT_RC, "Running\n"), base=True)
        self.assertEqual(code, mp.BASE_FAILED, why)

    def main_with(self, *flags: str) -> tuple[int | None, list[float | None]]:
        """mp.main on this file with `flags`, cargo replaced by a recorder of the bound
        each run received; (main's code, or None if it stopped on an argument error)"""
        bounds: list[float | None] = []

        def recorder(args: list[str], timeout: float | None = None) -> tuple[int, str]:
            bounds.append(timeout)
            return 0, OK3
        saved = mp.cargo_test
        mp.cargo_test = recorder
        try:
            code = mp.main(["--file", str(self.path), "--from", "r >= d", "--to", "r > d", "--base",
                            *flags, "--", "--lib", "x"])
        except SystemExit:
            code = None
        finally:
            mp.cargo_test = saved
        self.assertEqual(self.path.read_text(encoding="utf-8"), SRC, "the source is restored")
        return code, bounds

    def test_the_time_bound_given_to_main_reaches_every_run(self):
        code, bounds = self.main_with("--timeout", "2.5")
        self.assertEqual(code, mp.SURVIVED)
        self.assertEqual(bounds, [2.5, 2.5], "the base run and the mutated run each get the bound")
        code, bounds = self.main_with()
        self.assertEqual(code, mp.SURVIVED)
        self.assertEqual(bounds, [None, None], "no bound is given without --timeout")

    def test_a_time_bound_that_is_not_positive_is_refused_before_any_run(self):
        for s in ("0", "-1", "nan"):
            with self.subTest(timeout=s):
                code, bounds = self.main_with("--timeout", s)
                self.assertIsNone(code, "an argument error, not a probe result")
                self.assertEqual(bounds, [], "nothing ran")

    @unittest.skipUnless(os.name == "posix", "runs `sh` with a background job; the "
                         "tree test below covers every OS")
    def test_the_runner_stops_a_run_at_its_bound_and_its_children_with_it(self):
        # a shell that starts a child which would outlive it: the pipe closes only when the
        # whole group is gone, so the call returning soon shows the child was stopped too
        start = time.monotonic()
        rc, out = mp.run_bounded(["sh", "-c", "sleep 30 & sleep 30"], 0.5)
        self.assertEqual(rc, mp.TIMEOUT_RC)
        self.assertIn("time bound", out)
        self.assertLess(time.monotonic() - start, 10)
        rc, out = mp.run_bounded(["sh", "-c", "echo done"], 10)
        self.assertEqual((rc, out.strip()), (0, "done"))

    def test_the_runner_stops_a_child_and_the_grandchild_it_started(self):
        # a Python child starts a grandchild, writes both ids and sleeps; past the bound
        # neither may still run, on any OS (Windows has no process group to signal)
        with tempfile.TemporaryDirectory() as d:
            ids = Path(d) / "ids"
            child = (
                "import os, subprocess, sys, time\n"
                "g = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])\n"
                f"open({str(ids)!r}, 'w').write(f'{{os.getpid()}} {{g.pid}}')\n"
                "time.sleep(60)\n"
            )
            start = time.monotonic()
            rc, out = mp.run_bounded([sys.executable, "-c", child], 5)
            self.assertEqual(rc, mp.TIMEOUT_RC, out)
            self.assertLess(time.monotonic() - start, 30)
            pids = [int(x) for x in ids.read_text(encoding="utf-8").split()]
            self.assertEqual(len(pids), 2, pids)
            deadline = time.monotonic() + 10
            while any(alive(p) for p in pids) and time.monotonic() < deadline:
                time.sleep(0.1)
            self.assertEqual([p for p in pids if alive(p)], [], "left running after the bound")

    def test_counts_sum_every_result_line(self):
        self.assertEqual(mp.counts(OK3 + FAIL1), (2, 5, 1))
        self.assertEqual(mp.counts(""), (0, 0, 0))


def alive(pid: int) -> bool:
    """Whether process `pid` still runs (Windows: `tasklist`, POSIX: signal 0; a zombie
    the caller has not reaped counts as gone)."""
    if os.name == "nt":
        out = subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/FO", "CSV", "/NH"],
                             capture_output=True, text=True, check=False).stdout
        return f'"{pid}"' in out
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    try:
        st = subprocess.run(["ps", "-o", "stat=", "-p", str(pid)], capture_output=True,
                            text=True, check=False).stdout.strip()
    except OSError:
        return True
    return bool(st) and not st.startswith("Z")


if __name__ == "__main__":
    unittest.main(verbosity=1)
