#!/usr/bin/env python3
"""Tests for scripts/mutants_in_diff_plan.py (one rule per case)."""

from __future__ import annotations

import contextlib
import io
import re
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import mutants_in_diff_plan as mp  # noqa: E402

LIB = """\
pub mod math;
#[cfg(feature = "replay")]
pub mod replay;
/// doc between the attribute and the module
#[cfg(feature = "neural")]
/// more doc
pub mod neural;
#[cfg(all(feature = "wasm", not(feature = "std")))]
pub mod wasm_only;
#[cfg(any(feature = "ffi", feature = "python"))]
pub mod bindings_common;
#[cfg(feature = "python")]
pub mod python;
#[cfg(not(feature = "std"))]
pub mod no_std_alloc;
"""
CARGO = """\
[package]
name = "x"

[[test]]
name = "audit_replay"
required-features = ["std", "replay"]

[[test]]
name = "audit_math"
required-features = ["analytics"]

[[test]]
name = "python_replay_binding"
required-features = ["python"]
"""


def diff_of(*paths: str) -> str:
    return "".join(f"diff --git a/{p} b/{p}\n--- a/{p}\n+++ b/{p}\n@@ -1 +1 @@\n-a\n+b\n" for p in paths)


class Plan(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp())
        (self.root / "src").mkdir()
        (self.root / "tests").mkdir()
        (self.root / "src/lib.rs").write_text(LIB, encoding="utf-8")
        (self.root / "Cargo.toml").write_text(CARGO, encoding="utf-8")
        for t in ["audit_replay", "analytic_replay_in_memory", "audit_replayer_x", "audit_math",
                  "python_replay_binding", "audit_neural_net"]:
            (self.root / f"tests/{t}.rs").write_text("", encoding="utf-8")

    def plan(self, *paths, base=()):
        return mp.plan(diff_of(*paths), list(base), self.root)

    def test_a_gated_module_turns_its_feature_on(self):
        self.assertEqual(self.plan("src/replay.rs")["features"], ["replay"])

    def test_an_ungated_module_adds_no_feature_and_keeps_the_matrix_ones(self):
        p = self.plan("src/math.rs", base=["parallel"])
        # the module itself adds nothing; its test brings its required feature
        self.assertEqual(p["features"], ["analytics", "parallel"])
        self.assertEqual(p["tests"], ["audit_math"])

    def test_doc_comments_between_the_cfg_and_the_mod_line_are_skipped(self):
        self.assertIn("neural", self.plan("src/neural.rs")["features"])

    def test_tests_named_after_the_module_run_but_not_longer_names(self):
        # audit_replayer_x is a different word; the python binding test needs a
        # host-unbuildable feature and is left out
        self.assertEqual(self.plan("src/replay.rs")["tests"], ["analytic_replay_in_memory", "audit_replay"])

    def test_required_features_of_a_selected_test_are_added(self):
        self.assertEqual(self.plan("src/replay/store.rs")["features"], ["replay"])

    def test_a_module_that_needs_not_std_is_skipped_and_removed_from_the_diff(self):
        p = self.plan("src/wasm_only.rs", "src/math.rs")
        self.assertEqual(p["skipped"], ["src/wasm_only.rs"])
        self.assertNotIn("wasm_only", p["diff"])
        self.assertIn("src/math.rs", p["diff"])

    def test_a_not_std_module_is_skipped(self):
        self.assertEqual(self.plan("src/no_std_alloc.rs")["skipped"], ["src/no_std_alloc.rs"])

    def test_a_host_unbuildable_feature_skips_the_module(self):
        self.assertEqual(self.plan("src/python.rs")["skipped"], ["src/python.rs"])

    def test_any_takes_its_first_feature(self):
        self.assertEqual(self.plan("src/bindings_common.rs")["features"], ["ffi"])

    def test_files_outside_src_and_lib_rs_pass_through_unchanged(self):
        p = self.plan("src/lib.rs", "Cargo.toml")
        self.assertEqual((p["features"], p["tests"], p["skipped"]), ([], [], []))
        self.assertIn("Cargo.toml", p["diff"])

    # src/geom.rs is not gated in lib.rs; one function and one impl inside it are
    MATH = """\
pub fn plain() -> u8 {
    1
}

#[cfg(feature = "gpu-solver-bridge")]
/// doc between the attribute and the item
pub fn bridged(x: u8) -> u8 {
    let s = "a { brace in a string";
    x + 1 // } a brace in a comment
}

#[cfg(feature = "simd")]
impl Thing {
    fn inner(&self) -> u8 {
        if true {
            2
        } else {
            3
        }
    }
}
"""

    def changed(self, line: int) -> str:
        return f"diff --git a/src/geom.rs b/src/geom.rs\n--- a/src/geom.rs\n+++ b/src/geom.rs\n@@ -{line} +{line} @@\n-old\n+new\n"

    def plan_math(self, line: int):
        (self.root / "src/geom.rs").write_text(self.MATH, encoding="utf-8")
        return mp.plan(self.changed(line), [], self.root)

    def test_a_changed_line_in_an_item_gated_fn_turns_its_feature_on(self):
        # line 9: `x + 1` inside `bridged`
        self.assertEqual(self.plan_math(9)["features"], ["gpu-solver-bridge"])

    def test_a_changed_line_outside_the_gated_items_adds_no_feature(self):
        self.assertEqual(self.plan_math(2)["features"], [])
        # the blank line after the gated fn closes, before the impl's attribute
        self.assertEqual(self.plan_math(11)["features"], [])

    def test_a_changed_line_deep_in_a_gated_impl_turns_its_feature_on(self):
        # line 18: `3` inside the else of `inner`, two blocks below the impl
        self.assertEqual(self.plan_math(18)["features"], ["simd"])

    # a buildable, ungated file with one fn behind a host-unbuildable feature
    WASM_FN = """\
pub fn plain() -> u8 {
    1
}

#[cfg(feature = "wasm")]
pub fn magnet_force_at(x: u8) -> u8 {
    x + 1
}
"""

    def test_a_changed_fn_under_a_host_unbuildable_cfg_is_not_mutated_and_counted(self):
        (self.root / "src/geom.rs").write_text(self.WASM_FN, encoding="utf-8")
        d = ("diff --git a/src/geom.rs b/src/geom.rs\n--- a/src/geom.rs\n+++ b/src/geom.rs\n"
             "@@ -1,9 +1,9 @@\n pub fn plain() -> u8 {\n-    0\n+    1\n }\n \n #[cfg(feature = \"wasm\")]\n"
             " pub fn magnet_force_at(x: u8) -> u8 {\n-    x\n+    x + 1\n }\n")
        p = mp.plan(d, [], self.root)
        # the wasm-only line is no longer a changed line; the plain one still is
        self.assertEqual(p["not_exercised"], [{"file": "src/geom.rs", "lines": 1, "cfg": 'feature = "wasm"'}])
        self.assertEqual(mp.changed_lines(p["diff"]), [2])
        self.assertNotIn("wasm", p["features"])
        self.assertEqual(p["skipped"], [])
        # the hunk still reads as a valid diff: old side 9 + 1 neutralised line, new side 9
        self.assertIn("@@ -1,10 +1,9 @@", p["diff"])
        self.assertIn("\n     x + 1\n", p["diff"])

    def test_main_writes_the_not_exercised_count_to_the_summary(self):
        (self.root / "src/geom.rs").write_text(self.WASM_FN, encoding="utf-8")
        (self.root / "change.diff").write_text(self.changed(8), encoding="utf-8")
        summary = self.root / "summary.md"
        old = mp.ROOT
        mp.ROOT = self.root
        try:
            self.assertEqual(mp.main([str(self.root / "change.diff"), "--out", str(self.root / "planned.diff"),
                                      "--summary", str(summary)]), 0)
        finally:
            mp.ROOT = old
        self.assertEqual(summary.read_text(encoding="utf-8").splitlines(), [
            '- not exercised by this job: src/geom.rs: 1 changed line(s) under #[cfg(feature = "wasm")]',
            "- not exercised (cfg not compiled in this job): 1 changed line(s)"])

    # the two sides of one function, as src/solver.rs writes detect_sdf_contacts
    BOTH_SIDES = """\
pub fn plain() -> u8 {
    1
}

#[cfg(feature = "parallel")]
pub fn detect(x: u8) -> u8 {
    x + 1
}

#[cfg(not(feature = "parallel"))]
pub fn detect(x: u8) -> u8 {
    x + 2
}
"""

    def both_sides(self, *lines: int) -> str:
        return "".join(f"diff --git a/src/geom.rs b/src/geom.rs\n--- a/src/geom.rs\n+++ b/src/geom.rs\n"
                       f"@@ -{n} +{n} @@\n-old\n+new\n" for n in lines[:1]) + "".join(
            f"@@ -{n} +{n} @@\n-old\n+new\n" for n in lines[1:])

    def plan_both(self, lines, base=()):
        (self.root / "src/geom.rs").write_text(self.BOTH_SIDES, encoding="utf-8")
        return mp.plan(self.both_sides(*lines), list(base), self.root)

    def test_a_changed_not_feature_fn_keeps_the_other_side_s_feature_off_in_the_default_job(self):
        # line 8 is the parallel side, line 13 the not(parallel) side (12-08 nightly: the default job turned
        # parallel on for line 8, compiled line 13 out, and its two mutants read missed)
        p = self.plan_both([8, 13])
        self.assertEqual(p["features"], [])
        self.assertEqual(mp.changed_lines(p["diff"]), [13])
        self.assertEqual(p["not_exercised"], [{"file": "src/geom.rs", "lines": 1, "cfg": 'feature = "parallel"'}])

    def test_the_job_built_with_the_feature_tests_its_side_and_reports_the_not_side(self):
        p = self.plan_both([8, 13], base=["parallel"])
        self.assertEqual(p["features"], ["parallel"])
        self.assertEqual(mp.changed_lines(p["diff"]), [8])
        self.assertEqual([(n["file"], n["lines"], n["cfg"].replace(" ", "")) for n in p["not_exercised"]],
                         [("src/geom.rs", 1, 'not(feature="parallel")')])

    def test_with_only_the_feature_side_changed_the_feature_is_still_turned_on(self):
        p = self.plan_both([8])
        self.assertEqual(p["features"], ["parallel"])
        self.assertEqual((mp.changed_lines(p["diff"]), p["not_exercised"]), ([8], []))

    def test_a_not_side_change_alone_runs_without_the_feature(self):
        p = self.plan_both([13])
        self.assertEqual((p["features"], mp.changed_lines(p["diff"]), p["not_exercised"]), ([], [13], []))

    def test_a_feature_a_selected_test_requires_wins_and_the_not_side_is_reported(self):
        (self.root / "Cargo.toml").write_text(CARGO + '\n[[test]]\nname = "audit_geom"\n'
                                              'required-features = ["parallel"]\n', encoding="utf-8")
        (self.root / "tests/audit_geom.rs").write_text("", encoding="utf-8")
        p = self.plan_both([8, 13])
        self.assertEqual(p["features"], ["parallel"])
        self.assertEqual(mp.changed_lines(p["diff"]), [8])
        self.assertEqual(p["not_exercised"][0]["cfg"].replace(" ", ""), 'not(feature="parallel")')

    def test_a_file_with_only_host_unbuildable_changes_keeps_no_changed_line(self):
        (self.root / "src/geom.rs").write_text(self.WASM_FN, encoding="utf-8")
        p = mp.plan(self.changed(8), [], self.root)
        self.assertEqual(p["not_exercised"][0]["lines"], 1)
        self.assertEqual(mp.changed_lines(p["diff"]), [])

    # The rule of the old side: a neutralised line stands in the old file too, so the count of its
    # hunk grows by one and every later hunk of the file starts one line further down.
    FILE = "diff --git a/src/{0}.rs b/src/{0}.rs\n--- a/src/{0}.rs\n+++ b/src/{0}.rs\n"

    def renumbered(self, body: str, lines: set[int], name: str = "a") -> list[str]:
        """The hunk headers after `neutralise`; the diff holds together before and after it."""
        d = self.FILE.format(name) + body
        n = mp.check_hunks(d)
        out = mp.neutralise(d, lines)
        self.assertEqual(mp.check_hunks(out), n)
        self.assertEqual(mp.changed_lines(out), [x for x in mp.changed_lines(d) if x not in lines])
        return [r for r in out.split("\n") if r.startswith("@@")]

    def test_neutralise_keeps_other_hunks_and_moves_their_old_start(self):
        d = "@@ -1 +1,3 @@\n a\n+b\n+c\n@@ -10 +12 @@ fn x\n-x\n+y\n"
        # old start 10 = line 10 of the old file, now with `b` before it: 10 + 1
        self.assertEqual(self.renumbered(d, {2}), ["@@ -1,2 +1,3 @@", "@@ -11 +12 @@ fn x"])
        self.assertEqual(mp.neutralise(d, set()), d)

    def test_every_later_hunk_moves_by_the_sum_of_the_lines_before_it(self):
        d = ("@@ -1,2 +1,5 @@\n a\n+b\n+c\n+d\n e\n@@ -4 +7,2 @@\n f\n+g\n@@ -6 +10 @@\n-h\n+i\n"
             "@@ -9 +13 @@\n-j\n+k\n")
        # 3 lines in the first hunk (more than the 1 untouched line up to the second), 1 in the second
        self.assertEqual(self.renumbered(d, {2, 3, 4, 8}),
                         ["@@ -1,5 +1,5 @@", "@@ -7,2 +7,2 @@", "@@ -10 +10 @@", "@@ -13 +13 @@"])

    def test_a_hunk_with_an_empty_old_side_starts_at_its_first_line_once_it_has_one(self):
        # `-10,0`: inserted after old line 10; the first line it then holds is old line 11
        d = "@@ -10,0 +11,2 @@\n+a\n+b\n@@ -20 +22 @@\n-x\n+y\n"
        self.assertEqual(self.renumbered(d, {11}), ["@@ -11 +11,2 @@", "@@ -21 +22 @@"])
        self.assertEqual(self.renumbered(d, {12}), ["@@ -11 +11,2 @@", "@@ -21 +22 @@"])
        self.assertEqual(self.renumbered(d, {11, 12}), ["@@ -11,2 +11,2 @@", "@@ -22 +22 @@"])
        # a new file: its old side is line 0
        self.assertEqual(self.renumbered("@@ -0,0 +1,3 @@\n+a\n+b\n+c\n", {1, 2}), ["@@ -1,2 +1,3 @@"])

    def test_an_empty_old_side_after_a_neutralised_hunk(self):
        d = "@@ -1 +1,3 @@\n a\n+b\n+c\n@@ -10,0 +13,2 @@\n+d\n+e\n"
        # 2 lines before it: it still inserts after a line, now old line 12
        self.assertEqual(self.renumbered(d, {2, 3}), ["@@ -1,3 +1,3 @@", "@@ -12,0 +13,2 @@"])
        # and with a line of its own: old line 10 + 2 before + 1
        self.assertEqual(self.renumbered(d, {2, 3, 13}), ["@@ -1,3 +1,3 @@", "@@ -13 +13,2 @@"])

    def test_the_new_side_is_never_renumbered(self):
        # the second hunk only deletes: its new side is empty and stays `+11,0`
        d = "@@ -1 +1,3 @@\n a\n+b\n+c\n@@ -10,2 +11,0 @@\n-x\n-y\n@@ -20 +20 @@\n-p\n+q\n"
        self.assertEqual(self.renumbered(d, {2, 3}), ["@@ -1,3 +1,3 @@", "@@ -12,2 +11,0 @@", "@@ -22 +20 @@"])

    def test_the_sum_starts_again_in_the_next_file(self):
        gated = '#[cfg(feature = "wasm")]\nfn a() {\n    1;\n    2;\n}\n'
        d = ""
        for name in ("one", "two"):
            (self.root / f"src/{name}.rs").write_text(gated + "fn b() {}\n" * 6, encoding="utf-8")
            d += self.FILE.format(name) + "@@ -2 +2,3 @@\n fn a() {\n+    1;\n+    2;\n@@ -6 +8 @@\n-x\n+fn b() {}\n"
        self.assertEqual(mp.check_hunks(d), 4)
        out = mp.plan(d, [], self.root)["diff"]
        self.assertEqual(mp.check_hunks(out), 4)
        self.assertEqual([r for r in out.split("\n") if r.startswith("@@")], ["@@ -2,3 +2,3 @@", "@@ -8 +8 @@"] * 2)

    def test_check_hunks_names_the_file_and_the_hunk(self):
        f = self.FILE.format("a")
        first = "@@ -1,2 +1,3 @@\n a\n+b\n c\n"
        self.assertEqual(mp.check_hunks(f + first + "@@ -5 +6 @@\n-x\n+y\n\\ No newline at end of file\n"), 2)
        self.assertEqual(mp.check_hunks(""), 0)
        # a removed line that reads `-- x` and an added one that reads `++ x` are lines of the hunk
        self.assertEqual(mp.check_hunks(f + "@@ -1 +1 @@\n--- x\n+++ x\n"), 1)
        for body, said in [
            (first + "@@ -2 +4 @@\n-x\n+y\n", "starts before the end"),
            (first + "@@ -5 +5 @@\n-x\n+y\n", "untouched line"),
            (first + "@@ -10,0 +11 @@\n+y\n@@ -20 +20 @@\n-x\n+y\n", "untouched line"),
            ("@@ -2 +3 @@\n-x\n+y\n", "untouched line"),
            ("@@ -1,2 +1 @@\n-x\n+y\n", "early"),
            ("@@ -1 +1 @@\n-x\n+y\n+z\n", "more lines"),
            ("@@ -1 +1,2 @@\n-x\n-y\n+z\n", "more lines"),
            ("@@ nonsense\n", "not a hunk header"),
        ]:
            with self.subTest(said=said, body=body), self.assertRaisesRegex(ValueError, "src/a.rs.*" + said):
                mp.check_hunks(f + body)

    def test_check_hunks_wants_a_hunk_of_every_file_with_a_text_header(self):
        rename = ("diff --git a/src/foo.rs b/src/foo/mod.rs\nsimilarity index 100%\n"
                  "rename from src/foo.rs\nrename to src/foo/mod.rs\n")
        mode = "diff --git a/src/m.rs b/src/m.rs\nold mode 100644\nnew mode 100755\n"
        binary = "diff --git a/src/t.bin b/src/t.bin\nindex 1..2 100644\nBinary files a/src/t.bin and b/src/t.bin differ\n"
        good = self.FILE.format("a") + "@@ -1 +1 @@\n-x\n+y\n"
        self.assertEqual(mp.check_hunks(rename), 0)
        self.assertEqual(mp.check_hunks(rename + mode + good + binary), 1)
        for d in (self.FILE.format("lost"), good + self.FILE.format("lost"), self.FILE.format("lost") + good,
                  good + self.FILE.format("lost") + rename):
            with self.subTest(d=d), self.assertRaisesRegex(ValueError, "src/lost.rs: a `\\+\\+\\+` header and no hunk"):
                mp.check_hunks(d)
        with self.assertRaisesRegex(ValueError, "names no file"):
            mp.check_hunks("some text\n")

    def run_main(self, diff: str) -> tuple[int, str, str | None]:
        """(exit code, stderr, the planned diff written or None)"""
        change, out = self.root / "change.diff", self.root / "planned.diff"
        change.write_text(diff, encoding="utf-8")
        err = io.StringIO()
        with contextlib.redirect_stderr(err), contextlib.redirect_stdout(io.StringIO()):
            rc = mp.main([str(change), "--out", str(out), "--root", str(self.root)])
        return rc, err.getvalue(), out.read_text(encoding="utf-8") if out.exists() else None

    def test_a_range_of_renames_and_mode_changes_plans_nothing_and_says_so(self):
        rc, err, out = self.run_main(
            "diff --git a/src/foo.rs b/src/foo/mod.rs\nsimilarity index 100%\nrename from src/foo.rs\n"
            "rename to src/foo/mod.rs\ndiff --git a/src/math.rs b/src/math.rs\nold mode 100644\nnew mode 100755\n"
            "diff --git a/src/gone.rs b/src/gone.rs\ndeleted file mode 100644\n--- a/src/gone.rs\n+++ /dev/null\n"
            "@@ -1 +0,0 @@\n-x\n")
        self.assertEqual((rc, out), (0, ""))
        self.assertIn("0 hunk(s) checked, 0 changed .rs file(s)", err)
        self.assertIn("0 mutants, no changed line of Rust code outside tests/", err)

    def test_an_empty_plan_is_right_only_when_every_changed_file_is_named_as_skipped(self):
        rc, err, out = self.run_main(diff_of("src/python.rs", "tests/audit_math.rs"))
        self.assertEqual((rc, out), (0, ""))
        self.assertIn("1 changed .rs file(s) outside tests/ accounted for: 0 mutants, every one of them is skipped", err)
        given = diff_of("src/python.rs", "src/math.rs")
        with self.assertRaisesRegex(ValueError, "1 changed file.*src/math.rs"):
            mp.check_planned(given, "", ["src/python.rs"])
        # also when the planned diff is not empty
        with self.assertRaisesRegex(ValueError, "1 changed file.*src/python.rs"):
            mp.check_planned(given, diff_of("src/math.rs"), [])
        self.assertNotIn("0 mutants", mp.check_planned(given, diff_of("src/math.rs"), ["src/python.rs"]))

    def test_main_refuses_an_empty_plan_of_changed_code(self):
        old = mp.plan
        mp.plan = lambda *a: {**old(*a), "diff": ""}
        try:
            rc, err, out = self.run_main(diff_of("src/math.rs"))
        finally:
            mp.plan = old
        self.assertEqual((rc, out), (1, None))
        self.assertIn("src/math.rs", err)

    def test_an_added_line_that_reads_like_a_header_is_counted(self):
        # line 2 of the new file is `++ x`; the lines after it keep their numbers
        d = self.FILE.format("a") + "@@ -1,2 +1,5 @@\n a\n+++ x\n+b\n+c\n d\n"
        self.assertEqual(mp.changed_lines(d), [2, 3, 4])
        self.assertEqual(mp.changed_lines(d + self.FILE.format("b") + "@@ -5 +5 @@\n-x\n+y\n"), [2, 3, 4, 5])
        out = mp.neutralise(d, {3})
        self.assertIn("\n@@ -1,3 +1,5 @@\n a\n+++ x\n b\n+c\n d\n", out)
        self.assertEqual(self.renumbered("@@ -1,2 +1,5 @@\n a\n+++ x\n+b\n+c\n d\n", {2}), ["@@ -1,3 +1,5 @@"])

    def test_main_refuses_a_planned_diff_that_does_not_hold_together(self):
        (self.root / "src/geom.rs").write_text(self.WASM_FN, encoding="utf-8")
        change, out = self.root / "change.diff", self.root / "planned.diff"
        change.write_text(self.FILE.format("geom") + "@@ -2 +2 @@\n-x\n+    1\n@@ -2 +3 @@\n-x\n+}\n", encoding="utf-8")
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            self.assertEqual(mp.main([str(change), "--out", str(out), "--root", str(self.root)]), 1)
        self.assertIn("src/geom.rs: hunk `@@ -2 +3 @@` starts before the end", err.getvalue())
        self.assertFalse(out.exists())

    def test_changed_lines_are_counted_in_the_new_file(self):
        d = "@@ -1,3 +5,4 @@\n ctx\n-gone\n+new1\n+new2\n ctx\n@@ -20 +30 @@\n-x\n+y\n"
        self.assertEqual(mp.changed_lines(d), [6, 7, 30])

    def test_the_real_lib_rs_gates_analytics_bridge_behind_its_feature(self):
        gates = mp.module_gates(mp.cfg_spans(HERE.parent / "src/lib.rs"))
        self.assertEqual(mp.features_for(gates["analytics_bridge"]), (["analytics"], True))
        self.assertGreater(len(gates), 5, "the real lib.rs has gated modules")



# Every shape of an item header rustfmt writes, and the nodes inside an item that
# can carry their own cfg. A line ending in `// expect: <features>` (comma
# separated, `-` for none) is planned on its own and must turn on exactly those.
SHAPES = """\
#[cfg(feature = "alpha")]
pub fn long_signature<B: core::fmt::Debug + ?Sized>(
    first: &mut B, // expect: alpha
    second: u32,
) -> u32 {
    second + 1 // expect: alpha
}

#[cfg(feature = "alpha")]
pub fn with_where<T>(x: T) -> T
where
    T: Copy, // expect: alpha
{
    x // expect: alpha
}

#[cfg(feature = "alpha")]
pub fn brace_on_its_own_line()
{
    let _ = 1; // expect: alpha
}

#[cfg(all(
    feature = "alpha",
    feature = "beta",
))]
pub fn multi_line_cfg() -> u8 {
    7 // expect: alpha,beta
}

#[cfg(feature = "beta")]
pub const TABLE: [u8; 3] = [
    1, // expect: beta
    2,
    3,
];

pub struct Thing {
    plain: u8, // expect: -
    #[cfg(feature = "gamma")]
    gated: u8, // expect: gamma
}

impl Thing {
    pub fn plain(&self) -> u8 {
        self.plain // expect: -
    }

    #[cfg(feature = "gamma")]
    pub fn gated_method(
        &self,
    ) -> u8 {
        self.gated // expect: gamma
    }
}

pub enum Shape {
    Plain,
    #[cfg(feature = "delta")]
    Gated {
        side: u8, // expect: delta
    },
}

pub fn statements(s: &Shape, v: &mut Vec<u8>) -> u8 {
    #[cfg(feature = "delta")]
    let doubled = v
        .iter()
        .map(|x| x * 2) // expect: delta
        .count();
    #[cfg(feature = "delta")]
    v.push(
        3, // expect: delta
    );
    #[cfg(feature = "delta")]
    println!(
        "{}", 1 // expect: delta
    );
    match s {
        #[cfg(feature = "delta")]
        Shape::Gated { side } => {
            *side // expect: delta
        }
        _ => 0, // expect: -
    }
}

#[cfg(feature = "epsilon")]
pub fn outer() -> u8 {
    fn nested() -> u8 {
        5 // expect: epsilon
    }
    nested()
}

#[cfg(feature = "epsilon")]
mod inline_module {
    pub fn inside() -> u8 {
        6 // expect: epsilon
    }
}

pub trait Speak {
    #[cfg(feature = "epsilon")]
    fn default_method(&self) -> u8 {
        8 // expect: epsilon
    }
}

#[cfg(not(test))]
pub fn not_test() -> u8 {
    9 // expect: -
}

#[cfg_attr(feature = "zeta", derive(Debug))]
pub struct Derived {
    field: u8, // expect: -
}

pub fn decoys() -> &'static str {
    // #[cfg(feature = "zeta")] in a comment
    "#[cfg(feature = \\"zeta\\")] in a string" // expect: -
}

#[cfg(feature = "alpha")]
pub fn tricky_tokens<'a>(s: &'a str) -> char {
    let _raw = r#"} { } "#;
    let _ = s; // expect: alpha
    '{' // expect: alpha
}
pub fn after_tricky() -> u8 {
    0 // expect: -
}

#[cfg(any(feature = "beta", feature = "gamma"))]
pub fn either() -> u8 {
    1 // expect: beta
}

#[cfg(feature = "gamma")]
/// doc between the attribute and the item
pub fn documented() -> u8 {
    2 // expect: gamma
}
"""

FILE_GATED = """\
#![cfg(feature = "zeta")]

pub fn anything() -> u8 {
    1 // expect: zeta
}
"""


class Selection(unittest.TestCase):
    """Which integration tests a plan runs besides the ones named after the module."""

    CARGO = '[package]\nname = "x-pkg"\n\n[lib]\nname = "x_core"\npath = "src/lib.rs"\n'
    ORACLE = ("use x_core::cloth::Cloth;\n\n// mutants: fast\n#[test]\nfn counters_add_up() {}\n\n"
              "#[test]\nfn long_scene_settles() {}\n\n/// doc\n#[test]\n// mutants: fast\nfn passes_stop() {}\n")

    def setUp(self):
        self.root = Path(tempfile.mkdtemp())
        (self.root / "src").mkdir()
        (self.root / "tests").mkdir()
        (self.root / "src/lib.rs").write_text("pub mod cloth;\npub mod math;\npub mod rope;\npub mod knot;\n"
                                              "pub use cloth::{\n    Cloth, Pin as Tack,\n};\npub use rope::Rope;\n"
                                              "    pub use crate::rope::Inner;\npub use knot::*;\n", encoding="utf-8")
        (self.root / "Cargo.toml").write_text(self.CARGO, encoding="utf-8")
        self.write("audit_cloth", "#[test]\nfn a() {}\n")
        # the oracle of a cloth change under a name that does not hold the module's name
        self.write("analytic_self_contact", self.ORACLE)
        self.write("touch_layers", "use x_core::{math::Fix, cloth::{Cloth, Pin}};\n#[test]\nfn t() {}\n")
        self.write("other_crate", "use y_core::cloth::Cloth;\n#[test]\nfn o() {}\n")
        self.write("rope_only", "use x_core::rope::Rope;\n#[test]\nfn r() {}\n")

    def write(self, name: str, text: str) -> None:
        (self.root / f"tests/{name}.rs").write_text(text, encoding="utf-8")

    def plan(self, *paths):
        return mp.plan(diff_of(*paths), [], self.root)

    def test_a_test_file_that_names_the_changed_module_runs_whatever_its_file_name(self):
        p = self.plan("src/cloth.rs")
        self.assertEqual(p["tests"], ["analytic_self_contact", "audit_cloth", "touch_layers"])
        self.assertEqual(p["why"], {"analytic_self_contact": ["uses"], "audit_cloth": ["name"], "touch_layers": ["uses"]})

    def test_a_test_file_that_reaches_the_module_through_a_root_re_export_runs(self):
        self.write("integration", "use x_core::{math::Fix, Tack};\n#[test]\nfn i() {}\n")
        self.write("by_root_path", "#[test]\nfn b() { let _ = x_core::Cloth::new(); }\n")
        self.write("old_name", "use x_core::Pin;\n#[test]\nfn n() {}\n")       # re-exported as Tack only
        self.write("not_at_column_0", "use x_core::Inner;\n#[test]\nfn c() {}\n")
        p = self.plan("src/cloth.rs")
        self.assertEqual(p["tests"], ["analytic_self_contact", "audit_cloth", "by_root_path", "integration", "touch_layers"])
        self.assertEqual(p["why"]["integration"], ["uses"])
        self.assertEqual(self.plan("src/rope.rs")["tests"], ["rope_only"])

    def test_a_module_re_exported_with_a_star_is_reported(self):
        self.assertEqual(self.plan("src/knot.rs")["not_selected"], [{"module": "knot", "glob": True}])
        self.assertEqual(self.plan("src/cloth.rs")["not_selected"], [])

    def test_a_pub_use_the_plan_cannot_read_is_counted_and_reported(self):
        lib = self.root / "src/lib.rs"
        base = lib.read_text(encoding="utf-8")
        for extra, n, example in (
                ("pub use cloth::{inner::{Deep, Deeper}, Flat};\n", 1, "pub use cloth::{inner::{Deep, Deeper}, Flat};"),
                ("pub use self::rope::Knot;\n", 1, "pub use self::rope::Knot;"),
                ("pub use rope::{sub::Path, Other};\n", 1, "pub use rope::{sub::Path, Other};"),
                ("pub use cloth::{\n    a::{B},\n};\npub use self::rope::Knot;\n", 2, "pub use cloth::{ a::{B}, };")):
            with self.subTest(extra=extra):
                lib.write_text(base + extra, encoding="utf-8")
                got = [x for x in self.plan("src/math.rs")["not_selected"] if "unread_reexports" in x]
                self.assertEqual(got, [{"unread_reexports": n, "example": example}])
        lib.write_text(base, encoding="utf-8")
        self.assertEqual([x for x in self.plan("src/math.rs")["not_selected"] if "unread_reexports" in x], [])
        # a diff with no module of src/ plans no use selection: nothing to report
        lib.write_text(base + "pub use self::rope::Knot;\n", encoding="utf-8")
        self.assertEqual(self.plan("tests/rope_only.rs")["not_selected"], [])

    def test_the_summary_says_how_many_pub_use_statements_were_not_read(self):
        lib = self.root / "src/lib.rs"
        lib.write_text(lib.read_text(encoding="utf-8") + "pub use self::rope::Knot;\n", encoding="utf-8")
        d = self.root / "change.diff"
        d.write_text(diff_of("src/math.rs"), encoding="utf-8")
        s = self.root / "summary.md"
        old = mp.ROOT
        mp.ROOT = self.root
        try:
            self.assertEqual(mp.main([str(d), "--out", str(self.root / "o.diff"), "--summary", str(s)]), 0)
        finally:
            mp.ROOT = old
        self.assertIn("- not run: 1 `pub use` statement(s) of src/lib.rs are in a form the plan does not read "
                      "(e.g. `pub use self::rope::Knot;`)", s.read_text(encoding="utf-8"))

    def test_the_real_lib_rs_has_no_pub_use_the_plan_cannot_read(self):
        names, globs, unread = mp.reexports((mp.ROOT / "src" / "lib.rs").read_text(encoding="utf-8"))
        self.assertEqual((globs, unread), ([], []))
        self.assertGreater(len(names), 250)

    def test_the_test_file_the_diff_changes_runs_and_is_not_mutated(self):
        p = self.plan("src/math.rs", "tests/rope_only.rs")
        self.assertIn("rope_only", p["tests"])
        self.assertEqual(p["why"]["rope_only"], ["changed"])
        self.assertNotIn("tests/rope_only.rs", p["diff"])
        self.assertIn("src/math.rs", p["diff"])

    def test_a_changed_file_under_tests_that_is_not_a_target_selects_nothing(self):
        (self.root / "tests/support").mkdir()
        (self.root / "tests/support/scene.rs").write_text("", encoding="utf-8")
        p = self.plan("src/rope.rs", "tests/support/scene.rs", "tests/gone.rs")
        self.assertEqual(p["tests"], ["rope_only"])
        self.assertNotIn("tests/", p["diff"])

    def test_a_directory_target_is_named_by_its_directory(self):
        (self.root / "tests/suite").mkdir()
        (self.root / "tests/suite/main.rs").write_text("#[test]\nfn s() {}\n", encoding="utf-8")
        self.assertIn("suite", self.plan("src/math.rs", "tests/suite/main.rs")["tests"])

    def test_a_module_named_by_more_files_than_the_limit_adds_none_by_use_and_says_so(self):
        for k in range(mp.USE_LIMIT):
            self.write(f"user_{k}", "use x_core::cloth::Cloth;\n#[test]\nfn u%d() {}\n" % k)
        p = self.plan("src/cloth.rs", "tests/analytic_self_contact.rs")
        self.assertEqual(p["not_selected"], [{"module": "cloth", "files": mp.USE_LIMIT + 2, "limit": mp.USE_LIMIT}])
        # by name and by the diff still
        self.assertEqual(p["tests"], ["analytic_self_contact", "audit_cloth"])

    def test_a_file_that_says_it_covers_the_module_runs_past_the_use_limit(self):
        # 12-08 nightly: tests/sleep_skip.rs, the oracle of the park replay in src/solver.rs, was not run
        # because more than the limit of files name the solver
        self.write("park_cases", "//! mutants: covers rope, cloth\nuse x_core::cloth::Cloth;\n#[test]\nfn p() {}\n")
        self.write("wrong_module", "// mutants: covers clothing\n#[test]\nfn w() {}\n")
        self.write("prose", "// this file covers cloth, as `mutants: covers cloth` would say\n#[test]\nfn q() {}\n")
        for n in range(mp.USE_LIMIT + 1):
            self.write(f"user_{n}", "use x_core::cloth::Cloth;\n#[test]\nfn u() {}\n")
        p = self.plan("src/cloth.rs")
        self.assertEqual(p["why"]["park_cases"], ["covers"])
        self.assertEqual(sorted(p["tests"]), ["audit_cloth", "park_cases"])
        self.assertTrue(any(n.get("module") == "cloth" for n in p["not_selected"]))
        # without the change of a covered module it does not run
        self.assertNotIn("park_cases", self.plan("src/math.rs")["tests"])

    def test_covered_modules_reads_line_and_doc_comments(self):
        self.assertEqual(mp.covered_modules("//! mutants: covers solver\n"), {"solver"})
        self.assertEqual(mp.covered_modules("  // mutants: covers solver, islands\n"), {"solver", "islands"})
        self.assertEqual(mp.covered_modules("let s = \"mutants: covers solver\";\n"), set())

    def test_exactly_the_limit_still_runs_them(self):
        for k in range(mp.USE_LIMIT - 2):
            self.write(f"user_{k}", "use x_core::cloth::Cloth;\n#[test]\nfn u%d() {}\n" % k)
        p = self.plan("src/cloth.rs")
        self.assertEqual(p["not_selected"], [])
        self.assertEqual(len(p["tests"]), mp.USE_LIMIT + 1)

    def test_a_marked_file_runs_its_marked_tests_and_skips_the_others(self):
        p = self.plan("src/cloth.rs")
        self.assertEqual(p["skip"], ["long_scene_settles"])
        self.assertEqual(p["fast"], {"analytic_self_contact": [2, 3]})

    def test_a_file_without_a_mark_skips_nothing(self):
        p = self.plan("src/rope.rs")
        self.assertEqual((p["tests"], p["skip"], p["fast"]), (["rope_only"], [], {}))

    def test_a_marked_file_with_a_test_inside_a_module_fails_the_plan(self):
        self.write("analytic_self_contact", self.ORACLE + "mod deep {\n    #[test]\n    fn inner() {}\n}\n")
        with self.assertRaisesRegex(ValueError, "inner"):
            self.plan("src/cloth.rs")

    def test_a_skipped_name_another_selected_file_runs_fails_the_plan(self):
        self.write("audit_cloth", "#[test]\nfn long_scene_settles() {}\n")
        with self.assertRaisesRegex(ValueError, "long_scene_settles"):
            self.plan("src/cloth.rs")

    def test_the_summary_names_each_target_its_reason_and_what_was_not_run(self):
        d = self.root / "change.diff"
        d.write_text(diff_of("src/cloth.rs"), encoding="utf-8")
        s = self.root / "summary.md"
        old = mp.ROOT
        mp.ROOT = self.root
        try:
            self.assertEqual(mp.main([str(d), "--out", str(self.root / "o.diff"), "--summary", str(s)]), 0)
        finally:
            mp.ROOT = old
        text = s.read_text(encoding="utf-8")
        self.assertIn("- test target analytic_self_contact (uses): 2 of 3 tests (marked fast); a mutant missed here "
                      "is missed against this subset, run the file without skips before listing it as equivalent\n", text)
        self.assertIn("- test target audit_cloth (name)\n", text)

    def test_the_real_tree_selects_the_self_contact_oracle_for_a_cloth_change(self):
        # the case of 2026-11-22: the oracle of a cloth change lives in tests/analytic_self_contact.rs
        p = mp.plan(diff_of("src/cloth.rs"), [], mp.ROOT)
        self.assertIn("analytic_self_contact", p["tests"])
        self.assertIn("uses", p["why"]["analytic_self_contact"])
        # reaches Cloth only through the root (`use alice_physics_core::{.., Cloth, ..}`), name without "cloth"
        self.assertEqual(p["why"]["integration_physics"], ["uses"])
        self.assertEqual(p["not_selected"], [])
        self.assertEqual(mp.crate_names((mp.ROOT / "Cargo.toml").read_text(encoding="utf-8")),
                         ["alice_physics_core"])


class Wiring(unittest.TestCase):
    """The workflows that run a plan give it the test files of the diff and pass its skips on."""

    def test_every_workflow_that_plans_reads_tests_into_the_diff_and_passes_the_skips(self):
        seen = 0
        for wf in sorted((mp.ROOT / ".github/workflows").glob("*.yml")):
            text = wf.read_text(encoding="utf-8")
            # a workflow runs the plan itself, or through `mutants_nightly.py select` (which hands the
            # three values on in a file the step sources)
            direct = "python3 scripts/mutants_in_diff_plan.py" in text
            selected = 'select --tools "$tools"' in text
            if not (direct or selected):
                continue
            self.assertFalse(direct and selected, f"{wf.name}: one way of running the plan in a workflow")
            diffs = re.findall(r"git diff \S+ HEAD -- ([^>\n]*)> /tmp/change\.diff", text)
            self.assertTrue(diffs, wf.name)
            for d in diffs:
                self.assertIn("tests", d.split(), f"{wf.name}: the diff given to the plan leaves tests/ out")
                seen += 1
            runs = re.findall(r"cargo mutants --in-diff /tmp/planned\.diff --shard.*?2>&1", text, re.S)
            self.assertTrue(runs, wf.name)
            for r in runs:
                self.assertIn("${skips:+-- -- --exact $skips}", r, wf.name)
                self.assertIn("$tests", r, wf.name)
                seen += 1
            read = '. /tmp/select.env' if selected else 'json.load(sys.stdin)["skip"]'
            self.assertEqual(text.count(read), len(runs), wf.name)
        self.assertGreaterEqual(seen, 6, "no workflow was compared")


class Shapes(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp())
        (self.root / "src/outer").mkdir(parents=True)
        (self.root / "src/lib.rs").write_text(
            "pub mod shapes;\npub mod file_gated;\npub mod outer;\n", encoding="utf-8")
        (self.root / "Cargo.toml").write_text("[package]\nname = \"x\"\n", encoding="utf-8")
        (self.root / "src/shapes.rs").write_text(SHAPES, encoding="utf-8")
        (self.root / "src/file_gated.rs").write_text(FILE_GATED, encoding="utf-8")
        # a nested module gated where it is declared, by a multi-line attribute
        (self.root / "src/outer.rs").write_text(
            "#[cfg(all(\n    feature = \"eta\",\n))]\npub mod inner;\n", encoding="utf-8")
        (self.root / "src/outer/inner.rs").write_text("pub fn f() -> u8 {\n    1\n}\n", encoding="utf-8")

    def expectations(self, text: str) -> list[tuple[int, list[str]]]:
        out = []
        for n, line in enumerate(text.splitlines(), 1):
            if "// expect: " in line:
                want = line.split("// expect: ")[1].strip()
                out.append((n, [] if want == "-" else want.split(",")))
        return out

    def plan_line(self, path: str, line: int) -> list[str]:
        diff = f"diff --git a/{path} b/{path}\n--- a/{path}\n+++ b/{path}\n@@ -{line} +{line} @@\n-old\n+new\n"
        return mp.plan(diff, [], self.root)["features"]

    def test_every_marked_line_turns_on_exactly_its_features(self):
        checked = 0
        for path, text in (("src/shapes.rs", SHAPES), ("src/file_gated.rs", FILE_GATED)):
            for line, want in self.expectations(text):
                with self.subTest(path=path, line=line, text=text.splitlines()[line - 1].strip()):
                    self.assertEqual(self.plan_line(path, line), sorted(want))
                checked += 1
        self.assertGreaterEqual(checked, 25, "the fixtures mark every shape")

    def test_a_diff_path_with_backslashes_is_read_as_a_src_path(self):
        diff = "diff --git a/src\\lib.rs b/src\\lib.rs\n--- a/src\\lib.rs\n+++ b/src\\lib.rs\n@@ -2 +2 @@\n-o\n+n\n"
        (self.root / "src/lib.rs").write_text(
            "pub mod shapes;\n#[cfg(feature = \"theta\")]\npub use shapes::*;\n", encoding="utf-8")
        self.assertEqual(mp.plan(diff, [], self.root)["features"], ["theta"])

    def test_a_nested_module_gated_where_it_is_declared(self):
        self.assertEqual(self.plan_line("src/outer/inner.rs", 2), ["eta"])

    def test_a_file_that_does_not_parse_fails_the_plan(self):
        (self.root / "src/shapes.rs").write_text("pub fn broken( {\n", encoding="utf-8")
        with self.assertRaises(RuntimeError):
            self.plan_line("src/shapes.rs", 1)


class Cfg(unittest.TestCase):
    def test_not_test_code_is_not_compiled_by_the_test_run(self):
        # the mutants are tested with `cargo test`, where cfg(test) holds
        self.assertEqual(mp.features_for("not (test)"), ([], False))

    def test_not_std_is_unbuildable(self):
        self.assertEqual(mp.features_for('not (feature = "std")'), ([], False))

    def test_any_takes_its_first_satisfiable_alternative(self):
        self.assertEqual(mp.features_for('any (feature = "python" , feature = "ffi")'), (["ffi"], True))

    def test_not_any_needs_every_feature_off(self):
        self.assertEqual(mp.features_for('all (feature = "a" , not (any (feature = "b" , feature = "a")))'),
                         ([], False))

    def test_a_wasm_target_is_unbuildable(self):
        self.assertEqual(mp.features_for('all (target_arch = "wasm32" , feature = "a")'), ([], False))

    def test_compiled_with_evaluates_against_the_job_s_features(self):
        self.assertTrue(mp.compiled_with('not(feature = "parallel")', set()))
        self.assertFalse(mp.compiled_with('not(feature = "parallel")', {"parallel"}))
        self.assertTrue(mp.compiled_with('feature = "std"', set()))
        self.assertFalse(mp.compiled_with('feature = "wasm"', {"wasm"}))
        self.assertTrue(mp.compiled_with('any(feature = "a", feature = "b")', {"b"}))
        self.assertEqual(mp.features_off('all(feature = "simd", not(feature = "parallel"))'), {"parallel"})
        self.assertEqual(mp.features_off('feature = "wasm"'), set())

    def test_several_cfgs_joined_must_all_hold(self):
        self.assertEqual(mp.features_for('feature = "a" , feature = "b"'), (["a", "b"], True))


# --- the real src/: an attribute count the parser must match, and every gated span planned ---

def mask(src: str) -> str:
    """The source with comments, strings, raw strings and char literals blanked
    (newlines kept), by a lexer that does not share code with the parser."""
    out, i, n = [], 0, len(src)
    while i < n:
        c = src[i]
        if src.startswith("//", i):
            j = src.find("\n", i)
            j = n if j < 0 else j
            out.append(" " * (j - i))
            i = j
        elif src.startswith("/*", i):
            depth, j = 1, i + 2
            while j < n and depth:
                if src.startswith("/*", j):
                    depth, j = depth + 1, j + 2
                elif src.startswith("*/", j):
                    depth, j = depth - 1, j + 2
                else:
                    j += 1
            out.append("".join(ch if ch == "\n" else " " for ch in src[i:j]))
            i = j
        elif c == "r" and (m := re.match(r'r(#*)"', src[i:])) and not (i and (src[i - 1].isalnum() or src[i - 1] == "_")):
            close = '"' + m.group(1)
            j = src.find(close, i + len(m.group(0)))
            j = n if j < 0 else j + len(close)
            out.append("".join(ch if ch == "\n" else " " for ch in src[i:j]))
            i = j
        elif c == '"':
            j = i + 1
            while j < n and src[j] != '"':
                j += 2 if src[j] == "\\" else 1
            j += 1
            out.append("".join(ch if ch == "\n" else " " for ch in src[i:j]))
            i = j
        elif c == "'" and (m := re.match(r"'(\\.[^']*|[^\\'])'", src[i:])):
            out.append(" " * len(m.group(0)))
            i += len(m.group(0))
        else:
            out.append(c)
            i += 1
    return "".join(out)


def feature_attributes(src: str) -> int:
    """`#[cfg(...)]` outer and inner attributes whose expression names a feature,
    joined across lines by bracket balance."""
    code, count = mask(src), 0
    for m in re.finditer(r"#!?\s*\[\s*cfg\s*\(", code):
        depth, j = 1, m.end()
        while depth:
            depth += {"(": 1, ")": -1}.get(code[j], 0)
            j += 1
        if re.search(r"\bfeature\b", code[m.end():j]):
            count += 1
    return count


class RealSource(unittest.TestCase):
    SRC = HERE.parent / "src"

    def test_the_parser_finds_every_feature_attribute_of_src(self):
        compared = 0
        for f in sorted(self.SRC.rglob("*.rs")):
            text = f.read_text(encoding="utf-8")
            want = feature_attributes(text)
            got = sum(1 for s in mp.cfg_spans(f) if re.search(r"\bfeature\b", s.cfg))
            with self.subTest(file=str(f.relative_to(self.SRC))):
                self.assertEqual(got, want)
            compared += want
        self.assertGreater(compared, 200, "src/ has feature-gated items; none compared = blind")

    def test_every_gated_span_closes_on_balanced_brackets(self):
        checked = 0
        for f in sorted(self.SRC.rglob("*.rs")):
            lines = mask(f.read_text(encoding="utf-8")).splitlines()
            for s in mp.cfg_spans(f):
                body = "\n".join(lines[s.start - 1:s.end])
                for o, c in ("{}", "()", "[]"):
                    with self.subTest(file=f.name, span=(s.start, s.end), bracket=o):
                        self.assertEqual(body.count(o), body.count(c))
                last = lines[s.end - 1].rstrip()
                with self.subTest(file=f.name, span=(s.start, s.end), last=last):
                    self.assertTrue(last.endswith(("}", ";", ",", ")", "]")) or s.kind == "file")
                checked += 1
        self.assertGreater(checked, 200)

    def test_a_change_on_the_last_line_of_every_gated_span_turns_its_feature_on(self):
        """236 multi-line feature-gated fns were not seen by the line scanner; plan a
        one-line change at the closing line of every buildable gated span and
        require its features (the closing line is the one a line scanner loses)."""
        root = HERE.parent
        checked = 0
        for f in sorted(self.SRC.rglob("*.rs")):
            rel = f.relative_to(root).as_posix()
            module_feats, module_ok = mp.features_for(" , ".join(mp.module_path_gates(rel, root)))
            if not module_ok:
                continue
            for s in mp.cfg_spans(f):
                feats, ok = mp.features_for(s.cfg)
                if not ok or not feats or s.kind == "mod":
                    continue
                diff = f"diff --git a/{rel} b/{rel}\n--- a/{rel}\n+++ b/{rel}\n@@ -{s.end} +{s.end} @@\n-o\n+n\n"
                got = mp.plan(diff, [], root)["features"]
                with self.subTest(file=rel, span=(s.start, s.end)):
                    self.assertTrue(set(feats) <= set(got), f"{feats} not in {got}")
                checked += 1
        self.assertGreater(checked, 50, "buildable gated spans planned; none = blind")


if __name__ == "__main__":
    unittest.main()
