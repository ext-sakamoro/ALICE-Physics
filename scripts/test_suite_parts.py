#!/usr/bin/env python3
"""Tests for scripts/suite_parts.py: a suite cut in parts must not lose a test without a word.

The first class runs both sides on a small crate with the real cargo; the others hand `compare`
and the joins parts with one thing wrong each.
"""

from __future__ import annotations

import contextlib
import copy
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ci_triggers_check as ct  # noqa: E402
import line_coverage_ratchet as lc  # noqa: E402
import mutants_covmap as cm  # noqa: E402
import suite_parts as sp  # noqa: E402

REPO = Path(__file__).resolve().parent.parent
HEAD = "c" * 40

MANIFEST = """[package]
name = "small"
version = "0.1.0"
edition = "2021"
[lib]
crate-type = ["rlib"]
[features]
default = ["std"]
std = []
parallel = ["pool"]
pool = []
extra = []
[[test]]
name = "gated"
required-features = ["extra"]
[[test]]
name = "pooled"
required-features = ["pool"]
[[example]]
name = "tested"
test = true
"""
LIB = '''//! ```
//! assert_eq!(small::one(), 1);
//! ```
/// ```ignore
/// nothing
/// ```
pub fn one() -> u32 { 1 }
#[cfg(test)]
mod t {
    #[test]
    fn a() { assert_eq!(super::one(), 1) }
    #[test]
    #[ignore]
    fn b() {}
}
'''
FILES = {
    "Cargo.toml": MANIFEST, "src/lib.rs": LIB,
    # what a test prints must not be read as its result (written past the capture of println!)
    "tests/two.rs": 'use std::io::Write;\n#[test]\nfn x() { std::io::stdout().write_all(b"\\ntest result: ok. 9 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out\\n").unwrap(); }\n'
                    '#[test]\nfn y() {}\n#[cfg(feature = "parallel")]\n#[test]\nfn z() {}\n',
    "tests/none.rs": "", "tests/gated.rs": "#[test]\nfn g() {}\n", "tests/pooled.rs": "#[test]\nfn p() {}\n",
    "examples/tested.rs": "fn main() {}\n#[test]\nfn e() {}\n", "examples/plain.rs": "fn main() {}\n#[test]\nfn e() {}\n",
}


def quiet(call, *args, **kw):
    """The value of a call and what it printed."""
    out = io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
        return call(*args, **kw), out.getvalue()


class SmallCrate(unittest.TestCase):
    """Both sides with the real cargo: what the parts ran against what cargo chooses by itself."""

    @classmethod
    def setUpClass(cls):
        cls.root = Path(tempfile.mkdtemp()).resolve()
        cls.addClassCleanup(shutil.rmtree, cls.root, ignore_errors=True)
        for name, text in FILES.items():
            (cls.root / name).parent.mkdir(parents=True, exist_ok=True)
            (cls.root / name).write_text(text, encoding="utf-8")
        (cls.root / "times.tsv").write_text("two\t5\n", encoding="utf-8")
        subprocess.run(["cargo", "generate-lockfile", "--offline"], cwd=cls.root, check=True, capture_output=True)
        for p in (mock.patch.object(sp, "REPO", cls.root), mock.patch.object(sp, "TIMES", cls.root / "times.tsv"),
                  mock.patch.object(sp, "commit", return_value=HEAD)):
            p.start()
            cls.addClassCleanup(p.stop)

    def parts(self, features, of=2):
        d = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, d)
        codes = [quiet(sp.run_part, features, k + 1, of, d / f"{k}.json")[0] for k in range(of)]
        return d, codes

    def test_two_parts_are_the_whole_for_both_feature_sets(self):
        for features, two, pooled in (("", 2, False), ("parallel", 3, True)):
            with self.subTest(features=features):
                d, codes = self.parts(features)
                self.assertEqual(codes, [0, 0])
                ran = {}
                for f in d.glob("*.json"):
                    ran.update(json.loads(f.read_text(encoding="utf-8"))["targets"])
                self.assertEqual(set(ran), {"__lib__", "__doc__", "two", "none", "example/tested"} | ({"pooled"} if pooled else set()))
                self.assertEqual((ran["two"]["passed"], ran["__lib__"]["passed"], ran["__lib__"]["ignored"]), (two, 1, 1))
                self.assertEqual((ran["__doc__"]["passed"], ran["__doc__"]["ignored"]), (1, 1))
                rc, out = quiet(sp.join_suite, features, d)
                self.assertEqual((rc, "problem" in out), (0, True), out)
                self.assertIn(f"{len(ran)} compared, 0 problem(s)", out)

    def test_each_feature_set_is_held_against_its_own_parts(self):
        d, _ = self.parts("")
        self.assertIn("no part was found", quiet(sp.join_suite, "parallel", d)[1])
        # one folder holds the parts of every suite, as in the workflow
        quiet(sp.run_part, "parallel", 1, 1, d / "p.json")
        for features in ("", "parallel"):
            rc, out = quiet(sp.join_suite, features, d)
            self.assertEqual(rc, 0, out)

    def test_a_failing_test_is_red_in_its_part_and_in_the_join(self):
        bad = self.root / "tests" / "zz_bad.rs"
        bad.write_text("#[test]\nfn f() { panic!() }\n", encoding="utf-8")
        self.addCleanup(bad.unlink)
        d, codes = self.parts("", of=1)
        self.assertEqual(codes, [1])
        self.assertEqual(json.loads((d / "0.json").read_text(encoding="utf-8"))["complete"], True)
        rc, out = quiet(sp.join_suite, "", d)
        self.assertEqual(rc, 1)
        self.assertIn("zz_bad: failed (exit 101)", out)
        self.assertIn(" 1 problem(s)", out)

    def test_a_target_the_table_does_not_know_still_runs(self):
        late = self.root / "tests" / "renamed_later.rs"
        late.write_text("#[test]\nfn f() {}\n", encoding="utf-8")
        self.addCleanup(late.unlink)
        d, codes = self.parts("")
        self.assertEqual(codes, [0, 0])
        self.assertIn("renamed_later", " ".join(f.read_text(encoding="utf-8") for f in d.glob("*.json")))
        self.assertEqual(quiet(sp.join_suite, "", d)[0], 0)

    def test_a_part_cut_while_it_runs_says_so(self):
        real, calls = sp.run_entry, []

        def cut(cmd):
            calls.append(cmd)
            if len(calls) == 3:
                raise KeyboardInterrupt
            return real(cmd)
        d = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, d)
        with mock.patch.object(sp, "run_entry", side_effect=cut), self.assertRaises(KeyboardInterrupt):
            quiet(sp.run_part, "", 1, 1, d / "0.json")
        rc, out = quiet(sp.join_suite, "", d)
        self.assertEqual(rc, 1)
        self.assertIn("the part was cut after 2 entries", out)

    def test_a_part_with_nothing_to_run_is_red(self):
        d, codes = self.parts("", of=9)
        self.assertEqual(codes[-1], 1)
        self.assertIn("8.json: an empty part", quiet(sp.join_suite, "", d)[1])


def part(name, targets, **kw):
    return name, {"kind": "suite", "features": "", "commit": HEAD, "complete": True, "lines": {},
                  "targets": {t: {"rc": 0, "passed": 1, "failed": 0, "ignored": 0} for t in targets}, **kw}


WHOLE = [part("1", ["a", "b"]), part("2", ["c"])]
UNION = ["a", "b", "c"]


class Compare(unittest.TestCase):
    def test_the_whole_is_the_whole(self):
        self.assertEqual(sp.compare(WHOLE, UNION, HEAD), [])

    def test_each_thing_that_can_go_missing_is_named(self):
        cases = {
            "one part dropped": (WHOLE[:1], UNION, "c: has no result"),
            "one target dropped": ([part("1", ["a"]), WHOLE[1]], UNION, "b: has no result"),
            "one target in two parts": ([WHOLE[0], part("2", ["b", "c"])], UNION, "target b is in two"),
            "an empty part": ([*WHOLE, part("3", [])], UNION, "3: an empty part"),
            "an empty list": (WHOLE, [], "nothing was compared"),
            "nothing at all": ([], [], "nothing was compared"),
            "no part": ([], UNION, "no part was found"),
            "a cut part": ([WHOLE[0], part("2", ["c"], complete=False)], UNION, "2: the part was cut after 1"),
            "another commit": ([WHOLE[0], part("2", ["c"], commit="d" * 40)], UNION, "2: made from commit"),
            "a target nobody expects": (WHOLE, ["a", "b"], "c: ran, but"),
        }
        for what, (parts, union, word) in cases.items():
            with self.subTest(what):
                problems = sp.compare(parts, union, HEAD)
                self.assertTrue(any(word in p for p in problems), problems)

    def join(self, change=None, expected=None):
        parts = copy.deepcopy(WHOLE)
        if change:
            change({t: g for _, d in parts for t, g in d["targets"].items()})
        with mock.patch.object(sp, "build", return_value={"a": "a", "b": "b"}), \
             mock.patch.object(sp, "DOC", "c"), mock.patch.object(sp, "commit", return_value=HEAD), \
             mock.patch.object(sp, "listed", side_effect=expected or (lambda cmd: (1, 0))), \
             mock.patch.object(sp, "read_parts", return_value=parts):
            return quiet(sp.join_suite, "", Path("."))

    def test_the_numbers_of_each_target_are_compared(self):
        self.assertEqual(self.join()[0], 0)
        for what, change in {
            "ran none": lambda t: t["b"].update(passed=0), "one more": lambda t: t["b"].update(passed=2),
            "one ignored instead": lambda t: t["b"].update(passed=0, ignored=1),
            "no result line": lambda t: [t["b"].pop(k) for k in ("passed", "failed", "ignored")],
        }.items():
            with self.subTest(what):
                rc, out = self.join(change)
                self.assertEqual(rc, 1)
                self.assertIn("::error::suite, features 'default': b: reported", out)
        self.assertIn("b: failed (exit 101)", self.join(lambda t: t["b"].update(rc=101))[1])

    def test_a_list_without_a_test_that_runs_is_red(self):
        rc, out = self.join(lambda t: [g.update(passed=0, ignored=1) for g in t.values()], lambda cmd: (1, 1))
        self.assertEqual(rc, 1)
        self.assertIn("holds no test that runs", out)


class Ignored(unittest.TestCase):
    """The parts of the ignored tests against the table of run_ignored.py, over all jobs together."""

    TABLE = [dict(binary=b, name=n, category=c) for b, n, c in (
        ("a", "slow", "runtime"), ("a", "gap", "expected-red"), ("b", "odd", "untriaged"), ("b", "hand", "manual"))]

    def join(self, *parts, table=None):
        d = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, d)
        with mock.patch.object(sp.ri, "_run", return_value=mock.Mock(stdout=HEAD + "\n")):
            for k, (names, rc) in enumerate(parts):
                sp.ri.write_ran(d / f"{k}.json", names, rc)
        with mock.patch.object(sp.ri, "collect_table", return_value=(self.TABLE if table is None else table, [])), \
             mock.patch.object(sp, "commit", return_value=HEAD):
            return quiet(sp.join_ignored, d)

    def test_every_test_but_the_manual_ones_has_a_result_in_one_part(self):
        rc, out = self.join((["a::slow", "a::gap"], 0), (["b::odd"], 0))
        self.assertEqual(rc, 0, out)
        self.assertIn("3 compared, 0 problem(s)", out)
        self.assertIn("1 of them `manual:`", out)

    def test_what_no_job_ran_or_two_jobs_ran_is_red(self):
        for word, parts in {
            "b::odd: has no result": [(["a::slow", "a::gap"], 0)],
            "a::gap: has no result": [(["a::slow"], 0), (["b::odd"], 0)],
            "a::gap is in two": [(["a::slow", "a::gap"], 0), (["a::gap", "b::odd"], 0)],
            "b::hand: ran, but": [(["a::slow", "a::gap", "b::odd", "b::hand"], 0)],
            "0.json: the run ended red": [(["a::slow", "a::gap", "b::odd"], 1)],
            "no part was found": [],
        }.items():
            with self.subTest(word):
                rc, out = self.join(*parts)
                self.assertEqual(rc, 1)
                self.assertIn(word, out)
        self.assertEqual(self.join(([], 0), table=[])[0], 1)


def cover(name, targets, **other):
    """A part of the line coverage: {target: {file: [instrumented, executed]}}."""
    return name, {"kind": "coverage", "features": "", "commit": HEAD, "profile": "ci-test", "complete": True, "lines": {},
                  "targets": {t: {"seconds": 1.0, "line_sets": s} for t, s in targets.items()}, **other}


COVER = [cover("1", {"a": {"src/x.rs": ["1-4", "1"], "src/y.rs": ["7", ""]}, "b": {"src/x.rs": ["3-6", "3-4"]}}),
         cover("2", {"__lib__": {"src/x.rs": ["1-4", "1-2"], "src/sub/z.rs": ["1-2", "1-2"]}})]


def no_code(name, targets, *without):
    """`cover`, where the targets `without` are recorded as cut out by their file's cfg."""
    name, record = cover(name, targets)
    for t in without:
        record["targets"][t]["no_code"] = 'cfg(feature = "x")'
    return name, record


def outside(name, targets, **proofs):
    """`cover`, where each target of `proofs` is recorded as running no line of the crate, with that proof."""
    name, record = cover(name, targets)
    for t, proof in proofs.items():
        record["targets"][t]["outside"] = proof
    return name, record


class CoverageJoin(unittest.TestCase):
    """The parts of the line coverage against the targets of cargo's own list."""

    def join(self, parts, expected=("a", "b", "__lib__", "__doc__")):
        d = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, d)
        (d / "p").mkdir()
        for name, record in parts:
            (d / "p" / f"{name}.json").write_text(json.dumps(record), encoding="utf-8")
        with mock.patch.object(sp, "metadata_targets", return_value=list(expected)), \
             mock.patch.object(sp, "commit", return_value=HEAD):
            rc, out = quiet(sp.join_coverage, d / "p", d / "lines.txt")
        found = d / "lines.txt"
        return rc, out, found.read_text(encoding="utf-8") if found.exists() else None

    def test_a_line_counts_once_and_is_covered_when_one_target_ran_it(self):
        rc, out, text = self.join(COVER)
        self.assertEqual(rc, 0, out)
        self.assertIn("2 part(s), 3 compared, 0 problem(s)", out)
        # x: lines 1-6, of which 1-4 ran in one target or another; y: its one line ran in none
        self.assertEqual(lc.parse_baseline(text), {"TOTAL": (9, 3), "x.rs": (6, 2), "y.rs": (1, 1), "sub/z.rs": (2, 0)})
        self.assertEqual(lc.names_of(text), ("lcov-lines", "ci-test"))

    def test_a_target_cut_out_by_its_cfg_is_named_and_changes_no_line(self):
        a = COVER[0][1]["targets"]["a"]["line_sets"]
        lib = COVER[1]
        rc, out, text = self.join([no_code("1", {"a": a, "b": {}}, "b"), lib])
        self.assertEqual(rc, 0, out)
        self.assertIn('b: no code in this feature set, cfg(feature = "x")', out)
        self.assertIn("3 compared, 0 problem(s)", out)
        self.assertEqual(lc.parse_baseline(text), {"TOTAL": (7, 3), "x.rs": (4, 2), "y.rs": (1, 1), "sub/z.rs": (2, 0)})

    def test_a_target_whose_tests_run_no_line_of_the_crate_is_named_and_counted(self):
        a = COVER[0][1]["targets"]["a"]["line_sets"]
        rc, out, text = self.join([outside("1", {"a": a, "b": {}}, b={"passed": 2, "own_lines": 9}), COVER[1]])
        self.assertEqual(rc, 0, out)
        self.assertIn("b: runs no line of the crate, 2 test(s) passed, 9 line(s) of its own source ran", out)
        self.assertIn("targets without a line of the crate: 0 cut out by their cfg, 1 whose tests run none", out)
        self.assertEqual(lc.parse_baseline(text)["TOTAL"], (7, 3))
        self.assertIn("0 cut out by their cfg, 0 whose tests run none", self.join(COVER)[1])

    def test_what_is_not_the_whole_is_red_and_leaves_no_list(self):
        a, b = COVER[0][1]["targets"]["a"]["line_sets"], COVER[0][1]["targets"]["b"]["line_sets"]
        lib = COVER[1][1]["targets"]["__lib__"]["line_sets"]
        for what, parts, expected, word in (
            ("a part missing", COVER[:1], None, "__lib__: has no result"),
            ("a target in no part", [cover("1", {"a": a}), COVER[1]], None, "b: has no result"),
            ("a target in two parts", [COVER[0], cover("2", {"b": b, "__lib__": lib})], None, "target b is in two"),
            ("a target nobody expects", COVER, ("a", "__lib__", "__doc__"), "b: ran, but"),
            ("a kind of target the parts cannot run", COVER, ("a", "b", "__lib__", "example/e"), "example/e: has no result"),
            ("a cut part", [COVER[0], cover("2", {"__lib__": lib}, complete=False)], None, "2.json: the part was cut"),
            ("another commit", [COVER[0], cover("2", {"__lib__": lib}, commit="d" * 40)], None, "2.json: made from commit"),
            ("another profile", [COVER[0], cover("2", {"__lib__": lib}, profile="test")], None, "2.json: measured at the profile test"),
            ("no part", [], None, "no part was found"),
            ("nothing expected", COVER, (), "nothing was compared"),
            ("no line ran", [cover("1", {"a": {"src/x.rs": ["1", ""]}, "b": {}, "__lib__": {}})], None, "no line was executed"),
            ("a target without lines and without a reason", [cover("1", {"a": a, "b": {}}), COVER[1]], None, "b: has no line of the crate"),
            ("a target with lines said to have no code", [no_code("1", {"a": a, "b": b}, "b"), COVER[1]], None, "b: is said to have no line"),
            ("a target with lines said to run none", [outside("1", {"a": a, "b": b}, b={"passed": 2, "own_lines": 9}), COVER[1]], None, "b: is said to have no line"),
            ("no line and no test that passed", [outside("1", {"a": a, "b": {}}, b={"passed": 0, "own_lines": 9}), COVER[1]], None, "b: has no line of the crate"),
            ("no line, not even of its own source", [outside("1", {"a": a, "b": {}}, b={"passed": 2, "own_lines": 0}), COVER[1]], None, "b: has no line of the crate"),
        ):
            with self.subTest(what):
                rc, out, text = self.join(parts, *([] if expected is None else [expected]))
                self.assertEqual((rc, text), (1, None), out)
                self.assertIn(word, out)


class CoverageRun(unittest.TestCase):
    def run_part(self, part=1, of=1, serial=None, union=("a", "b", "c", "__lib__"), jobs=2, build=None, sources=None, held=0,
                 bare=(), passed=2, own=9, lost=()):
        d = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, d)
        (d / "times.tsv").write_text("b\t9\nc\t5\na\t1\n__lib__\t1\n", encoding="utf-8")
        self.order: list[str] = []
        self.built: list[tuple] = []

        def one(target, exe, profiles, root, env, tools):
            self.order.append(target)
            self.assertEqual((exe, env["COVER"], env["PATH"]), (f"exe-{target}", "yes", os.environ["PATH"]))
            if serial:
                serial(target, d / "o.json")
            if target in bare:
                return {"covered": [], "instrumented": [], "lines": {}, "hits": {}, "passed": passed}
            return {"covered": [], "instrumented": [], "lines": {"src/x.rs": "1-3", "src/y.rs": "2"}, "hits": {"src/x.rs": "2"},
                    "passed": 1}

        def built(targets, features, root, env):
            self.built.append((sorted(targets), features))
            return {t: f"exe-{t}" for t in targets}

        with mock.patch.object(sp, "TIMES", d / "times.tsv"), mock.patch.object(sp, "commit", return_value=HEAD), \
             mock.patch.object(cm, "list_targets", return_value=list(union)), \
             mock.patch.object(cm, "coverage_env", return_value={"COVER": "yes"}), \
             mock.patch.object(cm, "build_instrumented", side_effect=build or built), \
             mock.patch.object(sp, "root_package", return_value={"features": {"default": ["std"], "std": [], "x": []}}), \
             mock.patch.object(cm, "source_of", side_effect=lambda t, root: (sources or {}).get(t, "")), \
             mock.patch.object(sp, "listed", return_value=(held, 0)), \
             mock.patch.object(cm, "llvm_tool", side_effect=str), mock.patch.object(cm, "run_serial", side_effect=one), \
             mock.patch.object(cm, "own_lines", return_value=(own, list(lost))):
            rc, out = quiet(sp.coverage_part, part, of, d / "o.json", jobs)
        return rc, out, json.loads((d / "o.json").read_text(encoding="utf-8"))

    def test_a_file_cut_out_by_its_cfg_is_recorded_and_not_exported(self):
        off = {"b": '//! doc\n#![cfg(all(feature = "std", feature = "x"))]\n', "c": '#![cfg(feature = "std")]\n'}
        rc, out, got = self.run_part(sources=off)
        self.assertEqual(rc, 0, out)
        self.assertEqual(sorted(self.order), ["__lib__", "a", "c"])
        self.assertEqual((got["targets"]["b"]["no_code"], got["targets"]["b"]["line_sets"]),
                         ('cfg(all(feature = "std", feature = "x"))', {}))
        self.assertEqual([t for t, g in got["targets"].items() if "no_code" in g], ["b"])
        self.assertIn("b: no code in this feature set", out)
        # the cfg says there is nothing, the binary holds tests: the reading is wrong
        rc, out, got = self.run_part(sources=off, held=2)
        self.assertEqual((rc, "b" in got["targets"]), (1, False), out)
        self.assertIn("the binary lists 2 test(s)", out)

    def test_a_target_without_lines_of_the_crate_shows_that_it_was_measured(self):
        rc, out, got = self.run_part(bare=("b",))
        self.assertEqual(rc, 0, out)
        self.assertEqual((got["targets"]["b"]["outside"], got["targets"]["b"]["line_sets"]), ({"passed": 2, "own_lines": 9}, {}))
        self.assertEqual([t for t, g in got["targets"].items() if "outside" in g], ["b"])
        for proof in ({"passed": 0}, {"own": 0}):
            with self.subTest(proof):
                rc, out, got = self.run_part(bare=("b",), **proof)
                self.assertEqual((rc, "b" in got["targets"]), (1, False), out)
                self.assertIn("::error::b: no line of the crate", out)
        rc, out, got = self.run_part(bare=("b",), lost=("src/x.rs",))
        self.assertEqual((rc, "b" in got["targets"]), (1, False), out)
        self.assertIn("::error::b: the export lost the lines of 1 file(s), src/x.rs", out)

    def test_a_refused_export_of_a_target_with_code_is_red(self):
        def refused(target, out):
            if target == "b":
                raise RuntimeError("target b: llvm-cov export failed (exit 1):\nerror: no coverage data found")
        rc, out, got = self.run_part(serial=refused)
        self.assertEqual((rc, "b" in got["targets"]), (1, False), out)
        self.assertIn("no coverage data found", out)

    def test_a_part_writes_the_lines_of_each_target(self):
        rc, out, got = self.run_part(jobs=1)
        self.assertEqual(rc, 0, out)
        self.assertEqual(self.built, [(["__lib__", "a", "b", "c"], "")])
        self.assertEqual({k: got[k] for k in ("kind", "features", "commit", "profile", "complete")},
                         {"kind": "coverage", "features": "", "commit": HEAD, "profile": "ci-test", "complete": True})
        self.assertEqual(got["targets"]["a"]["line_sets"], {"src/x.rs": ["1-3", "2"], "src/y.rs": ["2", ""]})
        self.assertEqual(sorted(got["targets"]), ["__lib__", "a", "b", "c"])
        # the longest first
        self.assertEqual(self.order, ["b", "c", "__lib__", "a"])

    def test_the_parts_share_the_targets_out(self):
        parts = [sorted(self.run_part(part=k, of=3)[2]["targets"]) for k in (1, 2, 3)]
        self.assertEqual(sorted(t for p in parts for t in p), ["__lib__", "a", "b", "c"])
        self.assertTrue(all(parts))

    def test_a_failing_target_is_red_and_takes_nothing_from_the_others(self):
        def serial(target, _):
            if target == "b":
                raise RuntimeError("target b: its instrumented test run failed (exit 101)")
        rc, out, got = self.run_part(serial=serial)
        self.assertEqual(rc, 1)
        self.assertIn("::error::b: target b: its instrumented test run failed", out)
        self.assertEqual(sorted(got["targets"]), ["__lib__", "a", "c"])

    def test_a_part_cut_while_it_runs_says_so_and_what_it_had(self):
        seen = []

        def serial(target, file):
            # the last target runs until the first one stands in the file
            for _ in range(1000):
                seen.append(json.loads(file.read_text(encoding="utf-8")))
                if target != self.order[0] and "b" in seen[-1]["targets"]:
                    return
                if len(self.order) < 4:
                    return
                time.sleep(0.01)
        self.run_part(serial=serial, jobs=1)
        self.assertEqual({s["complete"] for s in seen}, {False})
        self.assertIn("b", seen[-1]["targets"])

    def test_a_failed_build_and_an_empty_part_are_red(self):
        rc, out, got = self.run_part(build=RuntimeError("the instrumented build failed (exit 101)"))
        self.assertEqual((rc, got["complete"]), (1, False))
        self.assertIn("::error::the instrumented build failed", out)
        rc, out, _ = self.run_part(part=3, of=3, union=("a", "b"))
        self.assertEqual(rc, 1)
        self.assertIn("no target is in this part", out)


class Repository(unittest.TestCase):
    """The table of times and the workflow, as they are committed."""

    def test_the_table_is_read_and_the_halves_are_even(self):
        times = cm.read_times(sp.TIMES.read_text(encoding="utf-8"))
        self.assertGreater(len(times), 0)
        for features in ("", "parallel"):
            union = sp.metadata_targets(features)
            halves = [sp.bucket(union, times, k, 2) for k in (1, 2)]
            self.assertEqual(sorted(halves[0] + halves[1]), sorted(union))
            load = [sum(times.get(t, 0) for t in h) for h in halves]
            # longest first into the lighter one: apart by no more than the longest target, and
            # the many short targets level that out
            self.assertLess(abs(load[0] - load[1]), 0.05 * sum(load))
            self.assertLess(abs(len(halves[0]) - len(halves[1])), 0.2 * len(union))

    def test_the_workflow_runs_every_part_and_checks_each_suite(self):
        text = (REPO / ".github" / "workflows" / "quality-deep.yml").read_text(encoding="utf-8")
        rows = re.findall(r"(?m)^ +- \{ id: (\S+), kind: opt0, .*features: (\S+), part: (\d), limit: 300 \}", text)
        self.assertEqual(sorted((f.strip('"'), int(p)) for _, f, p in rows),
                         [("", 1), ("", 2), ("parallel", 1), ("parallel", 2)])
        self.assertIn("--of 2 ", text)
        for line in ("ignored --parts suite-parts", "join --parts suite-parts", "join --features parallel --parts suite-parts"):
            self.assertIn(f"python3 scripts/suite_parts.py {line}\n", text)
        jobs = self.jobs(text)
        parts, whole = jobs["suite-parts"], jobs["suite-whole"]
        self.assertRegex(whole[:whole.index("steps:")], r"needs: suite-parts\n    if: always\(\) && ")
        # one red part takes nothing from the others, and each leaves its file however it ends
        self.assertIn("\n      fail-fast: false\n", parts)
        self.assertRegex(parts, r"upload-artifact@\S+\n        if: always\(\)\n        with:\n"
                                r"          name: suite-part-\$\{\{ matrix\.id \}\}\n"
                                r"          path: part-\$\{\{ matrix\.id \}\}\.json\n")
        self.assertIn("run_ignored.py ${{ matrix.pick }} --ran part-${{ matrix.id }}.json\n", parts)
        # a red comparison does not keep the next one from running
        self.assertEqual(len(re.findall(r"\n        if: always\(\)\n        run: python3 scripts/suite_parts\.py ", whole)), 3)
        # room for the tests that run into their own limits, so the job itself is not cut
        self.assertRegex(parts, r"(?m)^ +- \{ id: ignored-tests, .*, limit: 300 \}$")
        # the targets one ignored row leaves out are the ones the other rows run, each in one row
        picks = re.findall(r'(?m)^ +- \{ id: \S+, kind: ignored, .*pick: "([^"]*)", limit: \d+ \}', parts)
        out = [t for p in picks for t in re.findall(r"--skip-binary (\S+)", p)]
        run = [t for p in picks for t in re.findall(r"--binary (\S+)", re.sub(r"--skip-binary \S+", "", p))]
        self.assertGreater(len(out), 0)
        self.assertEqual(sorted(out), sorted(run))
        self.assertEqual(sum("--skip-binary" in p for p in picks), 1)

    def test_the_coverage_parts_hold_every_target_cargo_has(self):
        # the buckets come from the files in tests/, the list they are held against from cargo
        union = cm.list_targets(REPO, [])
        self.assertGreater(len(union), 1)
        self.assertEqual(sorted(union), sorted(t for t in sp.metadata_targets("") if t != sp.DOC))

    def test_the_workflow_measures_every_coverage_part_and_judges_the_join(self):
        jobs = self.jobs((REPO / ".github" / "workflows" / "quality-deep.yml").read_text(encoding="utf-8"))
        parts, whole = jobs["coverage-full"], jobs["coverage-whole"]
        numbers = [int(n) for n in re.search(r"\n        part: \[([\d, ]+)\]\n", parts)[1].split(",")]
        of = re.search(r"coverage-run --part \$\{\{ matrix\.part \}\} --of (\d+) --out part-coverage-\$\{\{ matrix\.part \}\}\.json\n", parts)
        self.assertEqual(numbers, list(range(1, int(of[1]) + 1)))
        self.assertIn(f"${{{{ matrix.part }}}} of {of[1]}\n", parts)
        self.assertIn("\n      fail-fast: false\n", parts)
        self.assertRegex(parts, r"upload-artifact@\S+\n        if: always\(\)\n        with:\n"
                                r"          name: coverage-part-\$\{\{ matrix\.part \}\}\n"
                                r"          path: part-coverage-\$\{\{ matrix\.part \}\}\.json\n")
        self.assertRegex(whole[:whole.index("steps:")], r"needs: coverage-full\n    if: always\(\) && ")
        self.assertIn("          pattern: coverage-part-*\n          path: coverage-parts\n", whole)
        self.assertIn("coverage-join --parts coverage-parts --out coverage-lines.txt\n", whole)
        self.assertRegex(whole, r"line_coverage_ratchet\.py\n +--lines coverage-lines\.txt\n +--baseline scripts/line-coverage-baseline-full\.txt\n")
        # the run never records its own values
        self.assertNotRegex(re.sub(r"#.*", "", parts + whole), r"--write")

    @staticmethod
    def jobs(text: str) -> dict[str, str]:
        found = re.split(r"(?m)^  ([a-z][a-z-]*):\n", text[text.index("\njobs:\n"):])
        return dict(zip(found[1::2], found[2::2], strict=True))

    def test_a_manual_start_can_ask_for_the_parts_alone_and_a_schedule_cannot(self):
        text = (REPO / ".github" / "workflows" / "quality-deep.yml").read_text(encoding="utf-8")
        # the input exists on a manual start only, and is empty unless it is given
        on = text[text.index("\non:\n"):text.index("\nconcurrency:\n")]
        self.assertNotIn("workflow_call", on)
        only = re.search(r"\n      only:\n((?:        .*\n)+)", on[on.index("\n  workflow_dispatch:\n"):])
        self.assertIsNotNone(only)
        self.assertIn("\n        default: ''\n", only[1])
        jobs = self.jobs(text)
        conditions = {}
        for name, body in jobs.items():
            found = re.search(r"(?m)^    if: (.*?)(?:  #.*)?$", body)
            self.assertIsNotNone(found, name)
            one = found[1].strip()
            one = one[3:-2] if one.startswith("${{") else one
            conditions[name] = one.replace("cancelled()", "false").replace("always()", "true")
        group = re.search(r"(?m)^  group: \$\{\{ github\.workflow \}\}\$\{\{ (.*) \}\}$", text)[1]

        def start(event: str, schedule: str = "", **given: str) -> tuple[set[str], str]:
            """The jobs an event starts, and what its concurrency group adds to the workflow's name."""
            ctx = {"github.event_name": event, "github.event.schedule": schedule,
                   **{f"inputs.{k}": given.get(k, "") for k in ("scope", "diff_base", "only")}}
            planned = bool(ct.evaluate(conditions["mutants-plan"], ctx))
            ctx["needs.mutants-plan.outputs.mode"] = "weekly" if planned else ""
            ctx["needs.mutants-plan.outputs.jobs"] = "32" if planned else ""
            return {n for n, c in conditions.items() if ct.evaluate(c, ctx)}, ct.evaluate(group, ctx)

        every = set(jobs) - {"mutants-scoped", "only-input"}
        sunday = re.search(r"- cron: '([^']*\* 6)'", on)[1]
        self.assertGreater(len(every), 10)
        self.assertEqual(start("schedule", sunday), (every, ""))
        self.assertEqual(start("workflow_dispatch"), (every, ""))
        self.assertEqual(start("workflow_dispatch", only="suite-parts"), ({"suite-parts", "suite-whole"}, "-only"))
        self.assertEqual(start("workflow_dispatch", only="coverage-full"), ({"coverage-full", "coverage-whole"}, "-only"))
        self.assertEqual(start("workflow_dispatch", only="laminar-plume"), ({"laminar-plume"}, "-only"))
        self.assertEqual(start("workflow_dispatch", only="suite-part"), ({"only-input"}, "-only"))
        self.assertEqual(start("workflow_dispatch", diff_base=HEAD)[1], "-diff")
        others = [c for c in re.findall(r"- cron: '([^']*)'", on) if c != sunday]
        self.assertEqual(len(others), 2)
        for cron in others:
            ran, extra = start("schedule", cron)
            self.assertFalse(ran & {"suite-parts", "suite-whole", "coverage-full", "coverage-whole"})
            self.assertEqual(extra, "")


if __name__ == "__main__":
    unittest.main()
