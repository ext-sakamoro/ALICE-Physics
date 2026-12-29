#!/usr/bin/env python3
"""Tests for scripts/run_ignored.py: a run that checked nothing must not pass."""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run_ignored as ri  # noqa: E402

RUNTIME = {"file": "tests/a.rs", "line": 3, "binary": "a", "name": "slow_one",
           "reason": "runtime: 40 s", "category": ri.CAT_RUNTIME}
GAP = {"file": "tests/a.rs", "line": 9, "binary": "a", "name": "gap_one",
       "reason": "src gap: not yet", "category": ri.CAT_EXPECTED_RED}

OK_RUN = (
    "running 2 tests\n"
    "test slow_one ... ok\n"
    "test gap_one ... FAILED\n"
    "test result: FAILED. 1 passed; 1 failed; 0 ignored; 0 measured; 9 filtered out\n"
)


def run_main(entries, binaries, runs, argv=(), features=None, built_by_axis=None, unread=()):
    """`main()` with the table, the build and the binaries replaced (a binary's run
    is given as (rc, output) of the whole binary, turned into run_binary's problems)."""
    def fake_run(label, exe, skip, budgets=None, only=None):
        rc, out = runs[exe]
        problems = []
        if rc == ri.TIMED_OUT:
            problems.append(f"`{label}::x` ran past 1 s and was killed")
        elif ri.crashed(rc, out):
            problems.append(f"`{label}::x` stopped before reporting (exit {rc})")
        return ri.parse_outcomes(out), out, problems
    def fake_build(extra):
        if built_by_axis is None:
            return binaries
        return built_by_axis(extra)
    with mock.patch.object(ri, "collect_table", return_value=(entries, [])), \
         mock.patch.object(ri, "unread_ignores", return_value=list(unread)), \
         mock.patch.object(ri, "build_binaries", side_effect=fake_build), \
         mock.patch.object(ri, "required_features", return_value=features or {}), \
         mock.patch.object(ri, "run_binary", side_effect=fake_run), \
         mock.patch.object(ri, "native_features", return_value="std"), \
         mock.patch.object(ri, "emit"), \
         mock.patch.object(sys, "argv", ["run_ignored.py", *argv]):
        return ri.main()


class ColouredOutput(unittest.TestCase):
    def test_libtest_coloured_lines_parse_like_plain_ones(self):
        plain = "test a ... ok\ntest b ... FAILED\ntest result: FAILED. 1 passed; 1 failed; 0 ignored\n"
        sgr0 = "\x1b(B\x1b[m"
        coloured = (f"test a ... \x1b[32mok{sgr0}\ntest b ... \x1b[31mFAILED{sgr0}\n"
                    f"test result: \x1b[31mFAILED{sgr0}. 1 passed; 1 failed; 0 ignored\n")
        self.assertEqual(ri.parse_outcomes(coloured), ri.parse_outcomes(plain))
        self.assertEqual(ri.parse_outcomes(coloured), {"a": "ok", "b": "FAILED"})
        self.assertFalse(ri.crashed(101, coloured), "a coloured summary line is a report, not a crash")


class Crash(unittest.TestCase):
    def test_a_normal_run_with_failures_is_not_a_crash(self):
        self.assertFalse(ri.crashed(101, OK_RUN))
        self.assertFalse(ri.crashed(0, OK_RUN.replace("FAILED. 1 passed; 1", "ok. 2 passed; 0")))

    def test_a_signal_or_a_missing_summary_is_a_crash(self):
        self.assertTrue(ri.crashed(-11, OK_RUN))
        self.assertTrue(ri.crashed(101, "running 2 tests\ntest slow_one ... ok\n"))
        self.assertTrue(ri.crashed(0, ""))


class Main(unittest.TestCase):
    def test_a_documented_run_passes(self):
        self.assertEqual(run_main([RUNTIME, GAP], [("a", "exe-a")], {"exe-a": (101, OK_RUN)}), 0)

    def test_a_crashed_binary_fails(self):
        out = "running 2 tests\ntest slow_one ... ok\n"
        self.assertEqual(run_main([RUNTIME, GAP], [("a", "exe-a")], {"exe-a": (-6, out)}), 1)

    def test_no_test_binary_fails(self):
        self.assertEqual(run_main([RUNTIME, GAP], [], {}), 1)

    def test_an_empty_table_fails(self):
        self.assertEqual(run_main([], [("a", "exe-a")], {"exe-a": (0, OK_RUN)}), 1)

    def test_a_binary_that_listed_nothing_fails_the_run(self):
        empty = "running 0 tests\ntest result: ok. 0 passed; 0 failed; 0 ignored; 0 measured; 9 filtered out\n"
        self.assertEqual(run_main([GAP], [("a", "exe-a")], {"exe-a": (0, empty)}), 1)

    def test_a_timed_out_test_fails_the_run(self):
        self.assertEqual(run_main([RUNTIME, GAP], [("a", "exe-a")], {"exe-a": (ri.TIMED_OUT, OK_RUN)}), 1)

    def test_binary_selects_its_targets_and_their_entries_and_skip_binary_leaves_them_out(self):
        other = dict(RUNTIME, binary="b", name="other_slow")
        ok_b = ("running 1 test\ntest other_slow ... ok\n"
                "test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 9 filtered out\n")
        bins = [("a", "exe-a"), ("b", "exe-b")]
        runs = {"exe-a": (101, OK_RUN), "exe-b": (0, ok_b)}
        # without the filter, b's entry is checked and passes too
        self.assertEqual(run_main([RUNTIME, GAP, other], bins, runs), 0)
        # b's runtime test fails: only the run that includes b sees it
        bad_b = (101, ok_b.replace("other_slow ... ok", "other_slow ... FAILED").replace("ok. 1 passed; 0 failed", "FAILED. 0 passed; 1 failed"))
        self.assertEqual(run_main([RUNTIME, GAP, other], bins, dict(runs, **{"exe-b": bad_b}), ["--skip-binary", "b"]), 0)
        self.assertEqual(run_main([RUNTIME, GAP, other], bins, dict(runs, **{"exe-b": bad_b}), ["--binary", "b"]), 1)
        self.assertEqual(run_main([RUNTIME, GAP, other], bins, runs, ["--binary", "b"]), 0)

    def test_a_runtime_test_that_did_not_run_fails(self):
        out = ("running 1 test\ntest gap_one ... FAILED\n"
               "test result: FAILED. 0 passed; 1 failed; 0 ignored; 0 measured; 9 filtered out\n")
        self.assertEqual(run_main([RUNTIME, GAP], [("a", "exe-a")], {"exe-a": (101, out)}), 1)



class RequiredFeatures(unittest.TestCase):
    """A test target with `required-features` is built on an axis of its own, with exactly
    those features; a target holding ignored tests that no axis built fails the run."""

    GATED = dict(RUNTIME, binary="g", name="slow_one")
    OK_G = ("running 1 test\ntest slow_one ... ok\n"
            "test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 9 filtered out\n")

    def test_the_gated_target_gets_an_axis_with_its_features(self):
        axes = ri.feature_axes(["g", "a", "g"], {"g": ["mpm2d"], "a": []})
        self.assertEqual(len(axes), 1)
        self.assertEqual(axes[0][1], ["--features", "mpm2d", "--test", "g"])

    def test_a_gated_target_built_on_its_axis_passes(self):
        def by_axis(extra):
            return [("g", "exe-g")] if "mpm2d" in extra else [("a", "exe-a")]
        self.assertEqual(run_main([RUNTIME, GAP, self.GATED], None, {"exe-a": (101, OK_RUN), "exe-g": (0, self.OK_G)},
                                  features={"g": ["mpm2d"]}, built_by_axis=by_axis), 0)

    def test_a_gated_target_left_unbuilt_fails(self):
        # the mutant the gate is for: the target's features dropped, so cargo skips it
        def by_axis(extra):
            return [("a", "exe-a")]
        self.assertEqual(run_main([RUNTIME, GAP, self.GATED], None, {"exe-a": (101, OK_RUN)},
                                  features={"g": ["mpm2d"]}, built_by_axis=by_axis), 1)

    def test_binary_builds_a_gated_target_with_its_features(self):
        seen = []
        def by_axis(extra):
            seen.append(list(extra))
            return [("g", "exe-g")] if "mpm2d" in extra else []
        self.assertEqual(run_main([self.GATED], None, {"exe-g": (0, self.OK_G)}, ["--binary", "g"],
                                  features={"g": ["mpm2d"]}, built_by_axis=by_axis), 0)
        self.assertEqual(seen, [["--features", "mpm2d", "--test", "g"]])

    def test_a_known_defect_is_expected_red(self):
        self.assertEqual(ri.classify("known defect: not yet"), ri.CAT_EXPECTED_RED)


class SourceGates(unittest.TestCase):
    """A target whose tests compile only under a feature its source names (`#![cfg(feature =
    ...)]`) gets an axis with that feature; any table entry that ran under no axis fails the run,
    whatever kept it from running."""

    CARGO = ('[package]\nname = "p"\n\n[features]\ndefault = ["std"]\nstd = []\n'
             'bridge = ["std"]\n\n[dependencies]\n')
    CFG = {"file": "tests/c.rs", "line": 4, "binary": "c", "name": "gap_c",
           "reason": "known defect: not yet", "category": ri.CAT_EXPECTED_RED}
    RAN_C = ("running 1 test\ntest gap_c ... FAILED\n"
             "test result: FAILED. 0 passed; 1 failed; 0 ignored; 0 measured; 0 filtered out\n")
    EMPTY = "running 0 tests\n\ntest result: ok. 0 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out\n"

    def repo(self, body):
        import tempfile

        root = Path(tempfile.mkdtemp())
        (root / "tests").mkdir()
        (root / "Cargo.toml").write_text(self.CARGO, encoding="utf-8")
        (root / "tests" / "c.rs").write_text(body, encoding="utf-8")
        return root

    def test_a_file_cfg_adds_its_feature_but_not_a_default_or_an_undeclared_one(self):
        root = self.repo('#![cfg(feature = "bridge")]\n#[cfg(feature = "std")]\nmod a {}\n'
                         '#[cfg(feature = "nope")]\nmod b {}\n#[cfg(not(feature = "bridge"))]\nmod c {}\n')
        with mock.patch.object(ri, "REPO", root):
            self.assertEqual(ri.source_gates({"c": [], "d": ["x"]}), {"c": ["bridge"], "d": ["x"]})

    def run_cfg(self, gates):
        """main() over a target `c` gated by `#![cfg(feature = "bridge")]`: built empty
        without the feature, holding its ignored test with it"""
        root = self.repo('#![cfg(feature = "bridge")]\n')
        def by_axis(extra):
            if "bridge" in extra:
                return [("c", "exe-c-bridge")]
            return [("a", "exe-a"), ("c", "exe-c-empty")]
        runs = {"exe-a": (101, OK_RUN), "exe-c-bridge": (101, self.RAN_C), "exe-c-empty": (0, self.EMPTY)}
        with mock.patch.object(ri, "REPO", root), mock.patch.object(ri, "source_gates", side_effect=gates):
            return run_main([RUNTIME, GAP, self.CFG], None, runs, features={"a": [], "c": []},
                            built_by_axis=by_axis)

    def test_a_cfg_gated_target_runs_on_its_axis(self):
        self.assertEqual(self.run_cfg(ri.source_gates), 0)

    def test_dropping_the_cfg_reading_leaves_the_entry_unrun_and_fails(self):
        # the mutant: the source gates are not read, so `c` is built only on the default axis,
        # empty; the name check (every entry ran under some axis) is what turns it red
        self.assertEqual(self.run_cfg(lambda f: f), 1)

    def test_an_expected_red_entry_that_no_binary_lists_fails(self):
        self.assertEqual(run_main([RUNTIME, GAP, self.CFG], [("a", "exe-a")], {"exe-a": (101, OK_RUN)}), 1)


class NamedTargets(unittest.TestCase):
    """The default axis names the targets of the table instead of building every one, and an
    ignored test the table has no entry for fails the run, since nothing else would show it."""

    LIB = dict(RUNTIME, file="src/x.rs", binary="<lib>", name="lib_slow")
    GATED = dict(RUNTIME, file="tests/g.rs", binary="g", name="gated_slow")
    LONE = dict(RUNTIME, file="tests/lib/m.rs", binary="m", name="module_slow")

    def axes(self, entries, features):
        seen = []

        def by_axis(extra):
            seen.append(list(extra))
            return []
        rc = run_main(entries, None, {}, features=features, built_by_axis=by_axis)
        return rc, seen

    def test_the_default_axis_names_the_lib_and_the_targets_of_the_table_alone(self):
        rc, seen = self.axes([RUNTIME, GAP, self.LIB, self.GATED], {"a": [], "g": ["mpm2d"], "unused": []})
        # not `g`: cargo refuses a named target whose required features are off; not `unused`
        self.assertEqual(seen[0], ["--lib", "--test", "a"])
        self.assertIn(["--features", "mpm2d", "--test", "g"], seen)
        self.assertEqual(rc, 1)  # nothing was built

    def test_a_target_left_out_is_not_built(self):
        seen = []

        def by_axis(extra):
            seen.append(list(extra))
            return []
        run_main([RUNTIME, dict(RUNTIME, binary="slow", name="other")], None, {}, argv=["--skip-binary", "slow"],
                 features={"a": [], "slow": []}, built_by_axis=by_axis)
        self.assertEqual(seen[0], ["--lib", "--test", "a"])

    def test_a_file_that_is_no_target_is_not_named_and_fails_the_run(self):
        def by_axis(extra):
            self.assertNotIn("m", extra)
            return [("a", "exe-a")]
        run = {"exe-a": (101, OK_RUN)}
        self.assertEqual(run_main([RUNTIME, GAP], None, run, features={"a": []}, built_by_axis=by_axis), 0)
        self.assertEqual(run_main([RUNTIME, GAP, self.LONE], None, run, features={"a": []}, built_by_axis=by_axis), 1)

    def test_an_ignore_without_an_entry_fails_a_run_that_is_whole_otherwise(self):
        bins, runs = [("a", "exe-a")], {"exe-a": (101, OK_RUN)}
        self.assertEqual(run_main([RUNTIME, GAP], bins, runs), 0)
        self.assertEqual(run_main([RUNTIME, GAP], bins, runs, unread=["tests/b.rs:3"]), 1)

    def test_the_file_of_what_ran_names_every_test_with_a_result_and_no_other(self):
        import tempfile

        path = Path(tempfile.mkdtemp()) / "ran.json"
        self.addCleanup(__import__("shutil").rmtree, path.parent)
        rc = run_main([RUNTIME, GAP], [("a", "exe-a")], {"exe-a": (101, OK_RUN)}, argv=["--ran", str(path)])
        got = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual((rc, got["rc"], got["kind"], got["complete"]), (0, 0, "ignored", True))
        self.assertEqual(sorted(got["targets"]), ["a::gap_one", "a::slow_one"])
        self.assertRegex(got["commit"], "^[0-9a-f]{40}$")
        # a test that did not run is not in it, and the run says it was red
        only = "running 1 test\ntest m::slow_one ... ok\n\ntest result: ok. 1 passed; 0 failed;\n"
        rc = run_main([RUNTIME, GAP], [("a", "exe-a")], {"exe-a": (0, only)}, argv=["--ran", str(path)])
        got = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual((rc, got["rc"], sorted(got["targets"])), (1, 1, ["a::slow_one"]))

    def test_every_form_the_table_does_not_hold_is_named_and_text_is_not(self):
        import tempfile

        root = Path(tempfile.mkdtemp())
        self.addCleanup(__import__("shutil").rmtree, root)
        (root / "tests").mkdir()
        (root / "tests" / "a.rs").write_text(
            '#[test]\n#[ignore = "runtime: 1 s"]\nfn held() {}\n'                  # line 2: held
            '#[test] #[ignore = "runtime: 1 s"]\nfn same_line() {}\n'              # line 4
            '#[cfg_attr(debug_assertions, ignore = "runtime: 1 s")]\nfn b() {}\n'  # line 6
            'macro_rules! m { () => {\n#[ignore]\n} }\n'                           # line 9
            '// #[ignore] in a comment\n/* #[ignore]\n#[test] #[ignore] */\n'
            'const S: &str = "#[ignore]"; const R: &str = r#"\n x #[ignore] "#;\n'
            "fn life<'a>(x: &'a str, c: char) -> bool { c == '\"' && x == \"#[ignore]\" }\n",
            encoding="utf-8")
        # in src/ and in subfolders, on line 2, which the table holds of tests/a.rs alone
        same_line = '#[test]\n#[test] #[ignore = "runtime: 1 s"]\nfn t() {}\n'
        for name in ("src/deep/b.rs", "tests/deep/c.rs"):
            (root / name).parent.mkdir(parents=True)
            (root / name).write_text(same_line, encoding="utf-8")
        with mock.patch.object(ri, "REPO", root):
            entries, _ = ri.collect_table()
            self.assertEqual([(e["name"], e["line"]) for e in entries], [("held", 2)])
            self.assertEqual(ri.unread_ignores(entries), ["tests/a.rs:4", "tests/a.rs:6", "tests/a.rs:9",
                                                          "tests/deep/c.rs:2", "src/deep/b.rs:2"])

    def test_a_file_the_library_takes_in_has_its_tests_twice(self):
        import tempfile

        root = Path(tempfile.mkdtemp())
        self.addCleanup(__import__("shutil").rmtree, root)
        for name, text in {
            "tests/taken.rs": '#[test]\n#[ignore = "runtime: 1 s"]\nfn slow() {}\n',
            "tests/own.rs": '#[test]\n#[ignore = "src gap: no"]\nfn gap() {}\n',
            "tests/quick.rs": "#[test]\nfn quick() {}\n",
            "src/a.rs": '#[cfg(test)]\n#[path = "../tests/quick.rs"]\nmod quick;\n// #[path = "../tests/own.rs"]\n',
            "src/deep/b.rs": '#[cfg(test)]\n#[path = "../../tests/taken.rs"]\nmod taken;\n#[path = "c.rs"]\nmod c;\n',
            "src/deep/c.rs": '#[test]\n#[ignore = "runtime: 2 s"]\nfn inside() {}\n',
        }.items():
            (root / name).parent.mkdir(parents=True, exist_ok=True)
            (root / name).write_text(text, encoding="utf-8")
        with mock.patch.object(ri, "REPO", root):
            entries, notes = ri.collect_table()
        self.assertEqual(sorted((e["binary"], e["name"], e["category"]) for e in entries), [
            ("<lib>", "inside", ri.CAT_RUNTIME), ("<lib>", "slow", ri.CAT_RUNTIME),
            ("own", "gap", ri.CAT_EXPECTED_RED), ("taken", "slow", ri.CAT_RUNTIME)])
        self.assertEqual(notes, [])
        # the copy that did not run is missed, though the one of the same name in its own target ran
        with_both = [("<lib>", "exe-lib"), ("taken", "exe-taken")]
        mine = [e for e in entries if e["name"] == "slow"]
        ok = "running 1 test\ntest m::slow ... ok\n\ntest result: ok. 1 passed; 0 failed;\n"
        none = "running 0 tests\n\ntest result: ok. 0 passed; 0 failed;\n"
        self.assertEqual(run_main(mine, with_both, {"exe-lib": (0, ok), "exe-taken": (0, ok)}), 0)
        self.assertEqual(run_main(mine, with_both, {"exe-lib": (0, none), "exe-taken": (0, ok)}), 1)

    def test_the_repository_has_none(self):
        entries, _ = ri.collect_table()
        self.assertGreater(len(entries), 0)
        self.assertEqual(ri.unread_ignores(entries), [])


class NamedTests(unittest.TestCase):
    """`--test`: some of one target's ignored tests, in the order given."""

    def run_ab(self, argv, listed=("m::slow_one", "m::gap_one")):
        order = []

        def fake_one(exe, name, timeout):
            order.append(name)
            word = "ok" if name.endswith("slow_one") else "FAILED"
            return f"test {name} ... {word}\ntest result: ok. 1 passed; 0 failed;\n", 0 if word == "ok" else 101
        with mock.patch.object(ri, "collect_table", return_value=([RUNTIME, GAP], [])), \
             mock.patch.object(ri, "unread_ignores", return_value=[]), \
             mock.patch.object(ri, "build_binaries", return_value=[("a", "exe-a")]), \
             mock.patch.object(ri, "required_features", return_value={"a": []}), \
             mock.patch.object(ri, "list_ignored", return_value=list(listed)), \
             mock.patch.object(ri, "run_one", side_effect=fake_one), \
             mock.patch.object(ri, "native_features", return_value="std"), \
             mock.patch.object(ri, "emit"), \
             mock.patch.object(sys, "argv", ["run_ignored.py", *argv]):
            return ri.main(), order

    def test_the_named_tests_run_in_the_order_given_and_no_other(self):
        self.assertEqual(self.run_ab(["--binary", "a", "--test", "gap_one", "--test", "slow_one"]),
                         (0, ["m::gap_one", "m::slow_one"]))
        self.assertEqual(self.run_ab(["--binary", "a", "--test", "slow_one", "--test", "gap_one"]),
                         (0, ["m::slow_one", "m::gap_one"]))
        self.assertEqual(self.run_ab(["--binary", "a", "--test", "gap_one"]), (0, ["m::gap_one"]))

    def test_a_named_test_the_binary_does_not_have_fails_the_run(self):
        self.assertEqual(self.run_ab(["--binary", "a", "--test", "gap_one", "--test", "slow_one"],
                                     listed=["m::slow_one"])[0], 1)

    def test_a_name_the_table_does_not_know_or_no_single_target_is_refused(self):
        for argv in (["--binary", "a", "--test", "nope"], ["--test", "slow_one"],
                     ["--binary", "a", "--binary", "b", "--test", "slow_one"],
                     ["--binary", "a", "--test", "slow_one", "--test", "slow_one"]):
            with self.subTest(argv=argv), self.assertRaises(SystemExit):
                self.run_ab(argv)


# a libtest binary in Python: `--list --ignored --format terse` lists three tests;
# `--exact NAME` runs one (`slow_*` sleeps, `crash_*` exits without a report)
FAKE_LIBTEST = """import sys, time
names = ["m::fast_one", "m::slow_one", "m::slow_two", "m::crash_one", "m::manual_one"]
a = sys.argv[1:]
if "--list" in a:
    print("\\n".join(f"{n}: test" for n in names)); sys.exit(0)
n = a[a.index("--exact") + 1]
if n.split("::")[-1].startswith("slow"):
    time.sleep(3)
if n.split("::")[-1].startswith("crash"):
    sys.exit(134)
print(f"test {n} ... ok"); print("test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 4 filtered out")
"""


class PerTest(unittest.TestCase):
    def fake(self):
        import tempfile

        with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as f:
            f.write(FAKE_LIBTEST)
        self.addCleanup(Path(f.name).unlink)
        orig = ri._run
        # run_binary builds libtest command lines; run them against the fake
        return mock.patch.object(ri, "_run", lambda cmd, **kw: orig([sys.executable, f.name, *cmd[1:]], **kw))

    def test_each_test_has_its_own_limit_and_a_slow_or_crashed_one_is_named(self):
        with self.fake():
            got, log, problems = ri.run_binary("b", "exe", ["manual_one"], timeout=2)
        # the two slow tests are killed each at its own limit; the fast one after them still ran
        self.assertEqual(got, {"fast_one": "ok"})
        self.assertEqual(problems, ["`b::m::slow_one` ran past 2 s (the limit) and was killed",
                                    "`b::m::slow_two` ran past 2 s (the limit) and was killed",
                                    "`b::m::crash_one` stopped before reporting (exit 134)"])
        self.assertNotIn("manual_one", log)

    def test_two_tests_each_under_the_limit_both_run_where_their_sum_is_over_it(self):
        with self.fake():
            got, _, problems = ri.run_binary("b", "exe", ["manual_one", "crash_one"], timeout=5)
        self.assertEqual(got, {"fast_one": "ok", "slow_one": "ok", "slow_two": "ok"})
        self.assertEqual(problems, [])

    def test_a_budget_lifts_one_test_over_the_limit_and_leaves_the_others_at_it(self):
        with self.fake():
            got, _, problems = ri.run_binary("b", "exe", ["manual_one", "crash_one"], timeout=2,
                                             budgets={"slow_one": 6})
        self.assertEqual(got, {"fast_one": "ok", "slow_one": "ok"})
        self.assertEqual(problems, ["`b::m::slow_two` ran past 2 s (the limit) and was killed"])

    def test_a_test_over_its_budget_is_a_timeout_with_no_outcome(self):
        with self.fake():
            got, _, problems = ri.run_binary("b", "exe", ["manual_one", "crash_one"], timeout=6,
                                             budgets={"slow_one": 1})
        # killed at its own 1 s, not at the 6 s limit; no verdict is recorded for it
        self.assertEqual(got, {"fast_one": "ok", "slow_two": "ok"})
        self.assertEqual(problems, ["`b::m::slow_one` ran past 1 s (its budget) and was killed"])

    def test_a_result_printed_before_the_kill_is_not_an_outcome(self):
        # a test that printed its red line and then hung past its budget: the line was
        # printed, but the kill decides; a src gap test must not read as "failed as documented"
        printed = "running 1 test\ntest m::slow_one ... FAILED\n"
        with mock.patch.object(ri, "list_ignored", return_value=["m::slow_one"]), \
             mock.patch.object(ri, "run_one", return_value=(printed, ri.TIMED_OUT)):
            got, _, problems = ri.run_binary("b", "exe", [], timeout=60, budgets={"slow_one": 5})
        self.assertEqual(got, {})
        self.assertEqual(problems, ["`b::m::slow_one` ran past 5 s (its budget) and was killed"])

    def test_the_names_come_from_the_binary_list(self):
        with self.fake():
            self.assertEqual(ri.list_ignored("exe"), ["m::fast_one", "m::slow_one", "m::slow_two", "m::crash_one",
                                                      "m::manual_one"])

class Budget(unittest.TestCase):
    def test_a_budget_is_read_from_the_reason(self):
        self.assertEqual(ri.budget_of("src gap: slow; budget 4800 s"), 4800)
        self.assertEqual(ri.budget_of("runtime: budget 60 s, one run"), 60)
        self.assertEqual(ri.budget_of(f"src gap: x; budget {ri.MAX_BUDGET} s"), ri.MAX_BUDGET)

    def test_a_reason_without_a_budget_has_none(self):
        self.assertIsNone(ri.budget_of("src gap: not yet"))
        self.assertIsNone(ri.budget_of("runtime: 40 s"))

    def test_a_malformed_budget_is_an_error_not_the_default(self):
        for bad in ("src gap: budget 80 min", "src gap: budget 0 s", "src gap: budget s",
                    "src gap: budget 1.5 s", "src gap: budget 60 s; budget 90 s",
                    "src gap: budget 060 s", f"src gap: budget {ri.MAX_BUDGET + 1} s"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                ri.budget_of(bad)

    def test_a_malformed_budget_fails_the_run(self):
        bad = dict(GAP, reason="src gap: x; budget 80 min", budget=None,
                   budget_error="budget must be written once as `budget <N> s`")
        self.assertEqual(run_main([RUNTIME, GAP], [("a", "exe-a")], {"exe-a": (101, OK_RUN)}), 0)
        self.assertEqual(run_main([RUNTIME, bad], [("a", "exe-a")], {"exe-a": (101, OK_RUN)}), 1)

    def test_the_budget_reaches_run_binary(self):
        seen = {}

        def fake_run(label, exe, skip, budgets=None, only=None):
            seen[label] = budgets
            return ri.parse_outcomes(OK_RUN), OK_RUN, []
        with_budget = dict(GAP, budget=4800, budget_error=None)
        with mock.patch.object(ri, "collect_table", return_value=([RUNTIME, with_budget], [])), \
             mock.patch.object(ri, "unread_ignores", return_value=[]), \
             mock.patch.object(ri, "build_binaries", return_value=[("a", "exe-a")]), \
             mock.patch.object(ri, "run_binary", side_effect=fake_run), \
             mock.patch.object(ri, "native_features", return_value="std"), \
             mock.patch.object(ri, "emit"), \
             mock.patch.object(sys, "argv", ["run_ignored.py"]):
            ri.main()
        self.assertEqual(seen["a"], {"gap_one": 4800})

    def test_an_expected_red_test_killed_at_its_budget_fails_the_run_instead_of_reading_as_red(self):
        # a src gap test that timed out has no outcome; the run fails, it is not "as documented"
        killed = ("running 1 test\ntest slow_one ... ok\n"
                  "test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 9 filtered out\n")
        self.assertEqual(run_main([RUNTIME, GAP], [("a", "exe-a")], {"exe-a": (ri.TIMED_OUT, killed)}), 1)


class ConsoleEncoding(unittest.TestCase):
    def test_list_prints_non_ascii_on_a_cp1252_console(self) -> None:
        # The Windows runner's console is cp1252; the table carries names
        # like `θ`, and printing them used to raise UnicodeEncodeError
        import os
        import subprocess

        env = dict(os.environ, PYTHONIOENCODING="cp1252", PYTHONUTF8="0")
        r = subprocess.run(
            [sys.executable, str(Path(__file__).with_name("run_ignored.py")), "--list"],
            capture_output=True,
            env=env,
        )
        self.assertEqual(r.returncode, 0, r.stderr.decode("utf-8", "replace")[-2000:])
        self.assertTrue(any(b > 0x7F for b in r.stdout), "the table printed no non-ASCII byte")


if __name__ == "__main__":
    unittest.main()
