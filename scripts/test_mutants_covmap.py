#!/usr/bin/env python3
"""Tests for scripts/mutants_covmap.py (one rule per case)."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import mutants_covmap as cm  # noqa: E402

ROOT = "/work/ALICE-Physics"
LCOV = f"""SF:{ROOT}/src/cloth.rs
DA:10,4
DA:11,0
DA:12,0
DA:20,1
end_of_record
SF:{ROOT}/src/consts.rs
end_of_record
SF:{ROOT}/src/joint.rs
DA:5,0
DA:6,0
end_of_record
SF:/home/runner/.cargo/registry/src/x/lib.rs
DA:1,9
end_of_record
"""


class ReadTimes(unittest.TestCase):
    def test_reads_target_and_seconds_and_skips_bad_lines(self):
        t = cm.read_times("# runner: x\n# total\t99\na\t1.5\t0\nb\t2\nbroken\nc\tnot-a-number\n")
        self.assertEqual(t, {"a": 1.5, "b": 2.0})


class FilesOf(unittest.TestCase):
    def test_covered_files_are_those_with_an_executed_line(self):
        self.assertEqual(cm.files_of(LCOV, ROOT)["covered"], ["src/cloth.rs"])

    def test_instrumented_files_are_those_with_a_counted_line(self):
        self.assertEqual(cm.files_of(LCOV, ROOT)["instrumented"], ["src/cloth.rs", "src/joint.rs"])

    def test_the_instrumented_lines_of_each_file_whatever_their_count(self):
        self.assertEqual(cm.files_of(LCOV, ROOT)["lines"], {"src/cloth.rs": "10-12,20", "src/joint.rs": "5-6"})

    def test_the_executed_lines_are_those_with_a_count_above_zero(self):
        self.assertEqual(cm.files_of(LCOV, ROOT)["hits"], {"src/cloth.rs": "10,20"})

    def test_files_outside_the_root_are_dropped(self):
        got = cm.files_of(LCOV, ROOT)
        self.assertFalse(any("registry" in f for f in got["covered"] + got["instrumented"] + list(got["lines"])))

    def test_windows_separators_on_either_side_match(self):
        win = "SF:C:\\w\\ALICE-Physics\\src\\cloth.rs\nDA:3,1\nend_of_record\n"
        self.assertEqual(cm.files_of(win, "C:\\w\\ALICE-Physics")["covered"], ["src/cloth.rs"])
        self.assertEqual(cm.files_of(win, "C:/w/ALICE-Physics")["lines"], {"src/cloth.rs": "3"})

    def test_a_trailing_slash_on_the_root_changes_nothing(self):
        self.assertEqual(cm.files_of(LCOV, ROOT + "/"), cm.files_of(LCOV, ROOT))


class TargetArgs(unittest.TestCase):
    def test_lib_and_integration_targets(self):
        self.assertEqual(cm.target_args(cm.LIB), ["--lib"])
        self.assertEqual(cm.target_args("analytic_cloth"), ["--test", "analytic_cloth"])


def fake_run(fail_target: str | None = None):
    def run(cmd, cwd=None, check=False, capture_output=False, text=False):
        if "--no-report" in cmd and fail_target and fail_target in cmd:
            return subprocess.CompletedProcess(cmd, 101, "test result: FAILED", "")
        if "report" in cmd:
            return subprocess.CompletedProcess(cmd, 0, LCOV, "")
        return subprocess.CompletedProcess(cmd, 0, "", "")
    return run


class RunTarget(unittest.TestCase):
    def test_a_passing_target_gives_its_files(self):
        with mock.patch.object(cm.subprocess, "run", side_effect=fake_run()):
            self.assertEqual(cm.run_target("analytic_cloth", "", Path(ROOT))["covered"], ["src/cloth.rs"])

    def test_a_failing_target_is_an_error_not_an_empty_entry(self):
        with mock.patch.object(cm.subprocess, "run", side_effect=fake_run("analytic_cloth")):
            with self.assertRaises(RuntimeError):
                cm.run_target("analytic_cloth", "", Path(ROOT))

    def test_the_profiles_are_cleaned_before_each_target(self):
        calls = []
        def rec(cmd, **kw):
            calls.append(cmd)
            return fake_run()(cmd, **kw)
        with mock.patch.object(cm.subprocess, "run", side_effect=rec):
            cm.run_target("analytic_cloth", "parallel", Path(ROOT))
        self.assertIn("clean", calls[0])
        self.assertIn("--profile", calls[1])
        self.assertIn("ci-test", calls[1])
        self.assertIn("parallel", calls[1])
        self.assertIn("--lcov", calls[2])


class ListTargets(unittest.TestCase):
    def make(self, d: Path) -> Path:
        (d / "tests" / "dirtest").mkdir(parents=True)
        (d / "tests" / "dirtest" / "main.rs").write_text("", encoding="utf-8")
        for n in ("a", "needs_gpu", "needs_wasm", "plain"):
            (d / "tests" / f"{n}.rs").write_text("", encoding="utf-8")
        (d / "Cargo.toml").write_text('[package]\nname = "x"\n\n[[test]]\nname = "needs_gpu"\nrequired-features = ["std", "gpu"]\n\n'
                                      '[[test]]\nname = "needs_wasm"\nrequired-features = ["wasm"]\n', encoding="utf-8")
        return d

    def test_targets_with_their_features_on_and_lib_last(self):
        with tempfile.TemporaryDirectory() as d:
            got = cm.list_targets(self.make(Path(d)), ["gpu"])
            self.assertEqual(got, ["a", "dirtest", "needs_gpu", "plain", cm.LIB])

    def test_a_target_whose_feature_is_off_is_left_out(self):
        with tempfile.TemporaryDirectory() as d:
            self.assertNotIn("needs_gpu", cm.list_targets(self.make(Path(d)), []))

    def test_a_host_unbuildable_target_is_left_out_even_when_asked(self):
        with tempfile.TemporaryDirectory() as d:
            self.assertNotIn("needs_wasm", cm.list_targets(self.make(Path(d)), ["wasm"]))


class TimeTargets(unittest.TestCase):
    def test_build_once_then_time_each_target(self):
        calls = []
        def run(cmd, **kw):
            calls.append(cmd)
            return subprocess.CompletedProcess(cmd, 0, "", "")
        ticks = iter([0.0, 2.5, 10.0, 10.4])
        with mock.patch.object(cm.subprocess, "run", side_effect=run):
            rows = cm.time_targets(["a", cm.LIB], "simd", Path(ROOT), clock=lambda: next(ticks))
        self.assertEqual(rows, [("a", 2.5, 0), (cm.LIB, 0.4, 0)])
        self.assertIn("--no-run", calls[0])
        self.assertEqual(sum("--no-run" in c for c in calls), 1)

    def test_a_failed_build_is_an_error(self):
        def run(cmd, **kw):
            return subprocess.CompletedProcess(cmd, 101 if "--no-run" in cmd else 0, "", "boom")
        with mock.patch.object(cm.subprocess, "run", side_effect=run):
            with self.assertRaises(RuntimeError):
                cm.time_targets(["a"], "", Path(ROOT))

    def test_times_writes_the_runner_and_fails_on_a_failed_target(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)
            (p / "t.txt").write_text("a\nb\n", encoding="utf-8")
            def run(cmd, **kw):
                return subprocess.CompletedProcess(cmd, 101 if "b" in cmd and "--test" in cmd else 0, "", "")
            with mock.patch.object(cm.subprocess, "run", side_effect=run):
                rc = cm.main(["times", "--targets", str(p / "t.txt"), "--root", ROOT, "--runner", "ubuntu-24.04 4 cpu",
                              "--out", str(p / "o.tsv")])
            self.assertEqual(rc, 1)
            text = (p / "o.tsv").read_text()
            self.assertTrue(text.startswith("# runner: ubuntu-24.04 4 cpu"))
            self.assertEqual(set(cm.read_times(text)), {"a", "b"})


class Main(unittest.TestCase):
    def test_buckets_then_join_round_trip(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)
            (p / "u.txt").write_text("a\nb\nc\n", encoding="utf-8")
            (p / "t.tsv").write_text("a\t10\nb\t1\n", encoding="utf-8")
            self.assertEqual(cm.main(["buckets", "--union", str(p / "u.txt"), "--times", str(p / "t.tsv"), "--k", "2",
                                      "--out", str(p / "b.json")]), 0)
            bs = json.loads((p / "b.json").read_text())["buckets"]
            self.assertEqual(sorted(t for b in bs for t in b), ["a", "b", "c"])
            parts = p / "parts"
            parts.mkdir()
            for i, b in enumerate(bs):
                (parts / f"{i}.json").write_text(json.dumps({"targets": {t: {"covered": [], "instrumented": []} for t in b},
                                                             "lines": {"src/a.rs": str(i + 1)}}))
            self.assertEqual(cm.main(["join", "--union", str(p / "u.txt"), "--parts", str(parts), "--out", str(p / "m.json")]), 0)
            self.assertEqual(json.loads((p / "m.json").read_text())["lines"], {"src/a.rs": "1-2"})

    def test_join_fails_on_a_missing_part(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)
            (p / "u.txt").write_text("a\nb\n", encoding="utf-8")
            (p / "parts").mkdir()
            (p / "parts" / "0.json").write_text(json.dumps({"targets": {"a": {"covered": [], "instrumented": []}}, "lines": {}}))
            self.assertEqual(cm.main(["join", "--union", str(p / "u.txt"), "--parts", str(p / "parts"), "--out", str(p / "m.json")]), 1)

    def test_run_fails_on_a_bucket_out_of_range_or_empty(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)
            (p / "b.json").write_text(json.dumps({"buckets": [["a"], []]}))
            self.assertEqual(cm.main(["run", "--buckets", str(p / "b.json"), "--bucket", "5", "--out", str(p / "o.json")]), 1)
            self.assertEqual(cm.main(["run", "--buckets", str(p / "b.json"), "--bucket", "1", "--out", str(p / "o.json")]), 1)

    def test_run_writes_the_union_of_its_targets_lines_once_per_part(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)
            (p / "b.json").write_text(json.dumps({"buckets": [["a", "b"]]}))
            with mock.patch.object(cm.subprocess, "run", side_effect=fake_run()):
                self.assertEqual(cm.main(["run", "--buckets", str(p / "b.json"), "--bucket", "0", "--root", ROOT,
                                          "--out", str(p / "o.json")]), 0)
            part = json.loads((p / "o.json").read_text())
            self.assertEqual(part["lines"], {"src/cloth.rs": "10-12,20", "src/joint.rs": "5-6"})
            self.assertEqual(sorted(part["targets"]), ["a", "b"])
            self.assertEqual(sorted(part["targets"]["a"]), ["covered", "instrumented"])

    def test_run_joins_the_lines_of_targets_that_report_different_lines(self):
        def run(cmd, **kw):
            if "report" in cmd:
                n = 7 if calls[-1] == "a" else 9
                return subprocess.CompletedProcess(cmd, 0, f"SF:{ROOT}/src/x.rs\nDA:{n},1\nend_of_record\n", "")
            if "--test" in cmd:
                calls.append(cmd[cmd.index("--test") + 1])
            return subprocess.CompletedProcess(cmd, 0, "", "")
        calls: list[str] = []
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)
            (p / "b.json").write_text(json.dumps({"buckets": [["a", "b"]]}))
            with mock.patch.object(cm.subprocess, "run", side_effect=run):
                self.assertEqual(cm.main(["run", "--buckets", str(p / "b.json"), "--bucket", "0", "--root", ROOT,
                                          "--out", str(p / "o.json")]), 0)
            self.assertEqual(json.loads((p / "o.json").read_text())["lines"], {"src/x.rs": "7,9"})

    def test_run_fails_when_a_target_fails(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)
            (p / "b.json").write_text(json.dumps({"buckets": [["a"]]}))
            with mock.patch.object(cm.subprocess, "run", side_effect=fake_run("a")):
                self.assertEqual(cm.main(["run", "--buckets", str(p / "b.json"), "--bucket", "0", "--root", ROOT,
                                          "--out", str(p / "o.json")]), 1)
            self.assertFalse((p / "o.json").exists())

    def test_buckets_fails_on_an_empty_union(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)
            (p / "u.txt").write_text("", encoding="utf-8")
            self.assertEqual(cm.main(["buckets", "--union", str(p / "u.txt"), "--k", "2", "--out", str(p / "b.json")]), 1)


class FakeSerial:
    """Stands in for cargo / rustc / the test executables / llvm-profdata / llvm-cov of the --jobs path.

    A test executable writes one profile into the directory its LLVM_PROFILE_FILE names, holding its own
    target name; `merge` records which profiles it was given; `export` reports, for each merged profile,
    the line given to that target in `lines`, so a target that merged another target's profile reports
    that target's line too."""

    def __init__(self, targets, lines, fail=None, no_profile=None):
        self.targets, self.lines, self.fail, self.no_profile = targets, lines, fail, no_profile
        self.merged: dict[str, list[str]] = {}
        self.runs: list[tuple[list, dict]] = []
        self.data: dict[str, list[str]] = {}
        self.exports: list[list[str]] = []
        self.lib_kind = "rlib"  # what cargo names for the manifest's `crate-type`

    def __call__(self, cmd, cwd=None, env=None, check=False, capture_output=False, text=False):
        cmd = [str(c) for c in cmd]
        if cmd[:3] == ["cargo", "llvm-cov", "show-env"]:
            return subprocess.CompletedProcess(cmd, 0, "export RUSTC_WRAPPER=/x/cargo-llvm-cov\nexport CARGO_LLVM_COV=1\n", "")
        if cmd[:2] == ["rustc", "--print"]:
            return subprocess.CompletedProcess(cmd, 0, "/sysroot\n", "")
        if cmd[:2] == ["rustc", "-vV"]:
            return subprocess.CompletedProcess(cmd, 0, "rustc 1\nhost: h\n", "")
        if cmd[:2] == ["cargo", "test"]:
            out = []
            for t in self.targets:
                if t == cm.LIB:
                    out.append(json.dumps({"executable": f"/bin/{t}", "target": {"name": "x", "kind": [self.lib_kind]}, "profile": {"test": True}}))
                else:
                    out.append(json.dumps({"executable": f"/bin/{t}", "target": {"name": t, "kind": ["test"]}, "profile": {"test": True}}))
            return subprocess.CompletedProcess(cmd, 0, "\n".join(out) + "\n", "")
        if cmd[0].startswith("/bin/"):
            t = cmd[0][len("/bin/"):]
            self.runs.append((cmd, dict(env or {})))
            if t == self.fail:
                return subprocess.CompletedProcess(cmd, 101, "test result: FAILED", "")
            if t != self.no_profile:
                pat = Path(env["LLVM_PROFILE_FILE"])
                pat.parent.mkdir(parents=True, exist_ok=True)
                (pat.parent / f"{t}-1.profraw").write_text(t, encoding="utf-8")
            return subprocess.CompletedProcess(cmd, 0, "", "")
        if cmd[0].endswith("llvm-profdata"):
            out = cmd[cmd.index("-o") + 1]
            raws = [c for c in cmd if c.endswith(".profraw")]
            self.data[out] = [Path(r).read_text(encoding="utf-8") for r in raws]
            return subprocess.CompletedProcess(cmd, 0, "", "")
        if cmd[0].endswith("llvm-cov"):
            self.exports.append(cmd)
            prof = cmd[cmd.index("-instr-profile") + 1]
            owner = cmd[-1][len("/bin/"):]
            self.merged[owner] = self.data[prof]
            body = "".join(f"DA:{self.lines[o]},1\n" for o in self.data[prof])
            return subprocess.CompletedProcess(cmd, 0, f"SF:{ROOT}/src/x.rs\n{body}end_of_record\n", "")
        raise AssertionError(f"unexpected command {cmd}")


class RunParallel(unittest.TestCase):
    def go(self, fake, targets, jobs=2):
        with tempfile.TemporaryDirectory() as d, mock.patch.object(cm.subprocess, "run", side_effect=fake), \
                mock.patch.object(cm.Path, "is_file", return_value=True):
            return cm.run_parallel(targets, "parallel", Path(ROOT), jobs, Path(d))

    def test_each_target_reports_only_its_own_profile(self):
        ts = ["a", "b", cm.LIB]
        fake = FakeSerial(ts, {"a": 1, "b": 2, cm.LIB: 3})
        got = self.go(fake, ts)
        self.assertEqual(fake.merged, {"a": ["a"], "b": ["b"], cm.LIB: [cm.LIB]})
        self.assertEqual({t: got[t]["lines"] for t in ts}, {"a": {"src/x.rs": "1"}, "b": {"src/x.rs": "2"}, cm.LIB: {"src/x.rs": "3"}})

    def test_the_library_is_known_by_every_crate_type_cargo_names_for_it(self):
        for kind in ("lib", "rlib", "dylib", "cdylib", "staticlib", "proc-macro"):
            fake = FakeSerial([cm.LIB], {cm.LIB: 3})
            fake.lib_kind = kind
            self.assertEqual(self.go(fake, [cm.LIB])[cm.LIB]["lines"], {"src/x.rs": "3"}, kind)
        for kind in ("bin", "example", "bench"):
            fake = FakeSerial([cm.LIB], {cm.LIB: 3})
            fake.lib_kind = kind
            with self.assertRaisesRegex(RuntimeError, "no test executable for __lib__"):
                self.go(fake, [cm.LIB])

    def test_the_files_left_out_are_those_cargo_llvm_cov_leaves_out(self):
        fake = FakeSerial(["a"], {"a": 1})
        self.go(fake, ["a"])
        (out,) = [c[len("-ignore-filename-regex="):] for c in fake.exports[0] if c.startswith("-ignore-filename-regex=")]
        for f in ("tests/a.rs", "src/x/tests/a.rs", "examples/e.rs", "benches/b.rs", "src/tests.rs", "src/x/tests.rs",
                  "src/cloth_killing_tests.rs", "src/a-tests.rs"):
            self.assertRegex(f"{ROOT}/{f}", out)
        for f in ("src/cloth.rs", "src/contests.rs", "src/tests_of.rs", "src/killing_test.rs", "src/latests/a.rs", "src/_tests.rs"):
            self.assertNotRegex(f"{ROOT}/{f}", out)

    def test_the_lines_of_the_own_source_are_read_without_the_filter(self):
        calls = []

        def llvm(cmd, capture_output, text):
            calls.append([str(c) for c in cmd])
            return subprocess.CompletedProcess(cmd, 0, "".join(
                f"SF:{ROOT}/{f}\n{body}end_of_record\n" for f, body in (
                    ("tests/a.rs", "DA:3,1\nDA:4,2\nDA:5,0\n"), ("tests/common/mod.rs", "DA:1,7\n"), ("src/x.rs", "DA:9,1\n"))), "")
        with mock.patch.object(cm.subprocess, "run", side_effect=llvm):
            tools = {"llvm-cov": "llvm-cov"}
            self.assertEqual(cm.own_lines("a", "/bin/a", Path("/p"), Path(ROOT), tools), (2, ["src/x.rs"]))
            # the lines of a shared helper or of the crate do not count for it
            self.assertEqual(cm.own_lines("b", "/bin/b", Path("/p"), Path(ROOT), tools), (0, ["src/x.rs"]))
        self.assertEqual(calls[0], ["llvm-cov", "export", "-format=lcov", "-instr-profile", "/p/a/merged.profdata", "/bin/a"])

    def test_the_tests_that_passed_are_counted(self):
        fake = FakeSerial(["a"], {"a": 1})
        self.assertEqual(self.go(fake, ["a"])["a"]["passed"], 0)
        real = fake.__call__

        def talks(cmd, **kw):
            r = real(cmd, **kw)
            if str(cmd[0]).startswith("/bin/"):
                r.stdout = "running 2 tests\ntest result: ok. 2 passed; 0 failed; 1 ignored\n"
            return r
        self.assertEqual(self.go(talks, ["a"])["a"]["passed"], 2)

    def test_each_target_runs_on_one_thread(self):
        fake = FakeSerial(["a", "b"], {"a": 1, "b": 2})
        self.go(fake, ["a", "b"])
        self.assertEqual(len(fake.runs), 2)
        for cmd, env in fake.runs:
            self.assertEqual(cmd[1:], ["--test-threads", "1"])
            self.assertEqual(env["RAYON_NUM_THREADS"], "1")
            self.assertEqual(env["CARGO_LLVM_COV"], "1")

    def test_the_report_leaves_out_test_example_and_bench_sources_as_cargo_llvm_cov_does(self):
        fake = FakeSerial(["a"], {"a": 1})
        self.go(fake, ["a"])
        self.assertEqual(len(fake.exports), 1)
        self.assertIn(f"-ignore-filename-regex={cm.IGNORE_FILES}", fake.exports[0])
        self.assertRegex("tests/analytic_shape.rs", cm.IGNORE_FILES)
        self.assertRegex("/w/ALICE-Physics/examples/x.rs", cm.IGNORE_FILES)
        self.assertNotRegex("/w/ALICE-Physics/src/tests_support.rs", cm.IGNORE_FILES)

    def test_the_same_part_as_one_target_at_a_time(self):
        ts = ["a", "b"]
        one = self.go(FakeSerial(ts, {"a": 1, "b": 2}), ts, jobs=1)
        many = self.go(FakeSerial(ts, {"a": 1, "b": 2}), ts, jobs=8)
        self.assertEqual(one, many)

    def test_a_failing_target_is_an_error(self):
        with self.assertRaises(RuntimeError):
            self.go(FakeSerial(["a", "b"], {"a": 1, "b": 2}, fail="b"), ["a", "b"])

    def test_a_target_that_wrote_no_profile_is_an_error(self):
        with self.assertRaises(RuntimeError):
            self.go(FakeSerial(["a", "b"], {"a": 1, "b": 2}, no_profile="a"), ["a", "b"])

    def test_a_target_the_build_did_not_give_is_an_error(self):
        fake = FakeSerial(["a"], {"a": 1, "b": 2})
        with self.assertRaises(RuntimeError):
            self.go(fake, ["a", "b"])


class MainJobs(unittest.TestCase):
    def test_run_with_jobs_writes_the_part_of_the_per_process_path(self):
        with tempfile.TemporaryDirectory() as d:
            b = Path(d) / "b.json"
            b.write_text(json.dumps({"buckets": [["a", "b"]]}), encoding="utf-8")
            out = Path(d) / "part.json"
            fake = FakeSerial(["a", "b"], {"a": 1, "b": 2})
            with mock.patch.object(cm.subprocess, "run", side_effect=fake), \
                    mock.patch.object(cm.Path, "is_file", return_value=True):
                rc = cm.main(["run", "--buckets", str(b), "--bucket", "0", "--root", ROOT, "--jobs", "2",
                              "--profiles", str(Path(d) / "prof"), "--out", str(out)])
            self.assertEqual(rc, 0)
            part = json.loads(out.read_text(encoding="utf-8"))
            self.assertEqual(sorted(part["targets"]), ["a", "b"])
            self.assertEqual(part["lines"], {"src/x.rs": "1-2"})

    def test_negative_jobs_is_an_error(self):
        with tempfile.TemporaryDirectory() as d:
            b = Path(d) / "b.json"
            b.write_text(json.dumps({"buckets": [["a"]]}), encoding="utf-8")
            self.assertEqual(cm.main(["run", "--buckets", str(b), "--bucket", "0", "--jobs", "-1",
                                      "--out", str(Path(d) / "p.json")]), 1)


class FileCfg(unittest.TestCase):
    """Whether a file is in a build, read from its `#![cfg(...)]`."""

    def test_a_predicate_has_the_value_rustc_gives_it(self):
        on = {"std", "a"}
        for text, want in (
            ('feature = "std"', True), ('feature = "x"', False), ("test", True), ("unix", None), ('target_os = "linux"', None),
            ('all(feature = "std", feature = "a",)', True), ('all(feature = "std", feature = "x")', False), ("all()", True),
            ('any(feature = "x", feature = "a")', True), ('any(feature = "x", feature = "y")', False), ("any()", False),
            ('not(feature = "x")', True), ('not(any(feature = "x", feature = "a"))', False),
            # what the target decides stays open unless the rest settles it
            ('all(unix, feature = "x")', False), ('all(unix, feature = "a")', None), ('any(unix, feature = "a")', True),
            ('any(unix, feature = "x")', None), ("not(unix)", None),
        ):
            self.assertIs(cm.cfg_value(text, on), want, text)
        for text in ("", "all(", 'feature = "x" feature', "feature = ", "all(test", "not(test, test)", "some(test)", "test;"):
            with self.assertRaises(ValueError, msg=text):
                cm.cfg_value(text, on)

    def test_only_a_cfg_of_the_whole_file_that_is_off_takes_it_out(self):
        gated = '//! doc\n#![cfg(all(\n    feature = "std",\n    feature = "x"\n))]\nuse a::b;\n'
        self.assertEqual(cm.left_out(gated, {"std"}), 'cfg(all( feature = "std", feature = "x" ))')
        self.assertIsNone(cm.left_out(gated, {"std", "x"}))
        for text in ('#[cfg(feature = "x")]\nmod a;\n', '// #![cfg(feature = "x")]\n', '#![cfg(windows)]\n', "",
                     '#![cfg_attr(feature = "x", allow(dead_code))]\n'):
            self.assertIsNone(cm.left_out(text, set()), text)
        self.assertIsNotNone(cm.left_out('#![cfg(feature = "std")]\n#![cfg(feature = "x")]\n', {"std"}))

    def test_a_failing_tool_says_what_it_said(self):
        with self.assertRaises(RuntimeError) as e:
            cm.tool([sys.executable, "-c", "import sys; sys.exit('error: no coverage data found')"], "a")
        self.assertIn("no coverage data found", str(e.exception))
        self.assertEqual(cm.tool([sys.executable, "-c", "print('x')"], "a"), "x\n")


if __name__ == "__main__":
    result = unittest.main(exit=False, verbosity=1).result
    n = result.testsRun
    if n < 33:
        print(f"error: only {n} test(s) ran (expected at least 33)", file=sys.stderr)
        sys.exit(1)
    sys.exit(0 if result.wasSuccessful() else 1)
