#!/usr/bin/env python3
"""Tests for scripts/line_coverage_ratchet.py (one rule per case)."""

from __future__ import annotations

import io
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import line_coverage_ratchet as lc  # noqa: E402

HEADER = ("Filename   Regions    Missed Regions     Cover   Functions  Missed Functions  Executed       "
          "Lines      Missed Lines     Cover    Branches   Missed Branches     Cover\n" + "-" * 80 + "\n")


def summary(rows: dict[str, tuple[int, int]]) -> str:
    out = HEADER
    tl = tm = 0
    for name, (lines, missed) in rows.items():
        tl, tm = tl + lines, tm + missed
        out += f"{name}  10  1  90.00%  5  0  100.00%  {lines}  {missed}  {lc.pct(lines, missed):.2f}%  0  0  -\n"
    out += "-" * 80 + f"\nTOTAL  100  10  90.00%  50  5  90.00%  {tl}  {tm}  {lc.pct(tl, tm):.2f}%  0  0  -\n"
    return out


BASE = {"a.rs": (1000, 100), "b.rs": (400, 40), "tiny.rs": (20, 0)}


class Ratchet(unittest.TestCase):
    def run_with(self, now: dict[str, tuple[int, int]], base=BASE) -> tuple[int, str]:
        d = Path(tempfile.mkdtemp())
        (d / "s.txt").write_text(summary(now), encoding="utf-8")
        (d / "b.txt").write_text(lc.baseline_text(lc.parse_summary(summary(base)), lc.TABLE_NAMES), encoding="utf-8")
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = lc.main(["--summary", str(d / "s.txt"), "--baseline", str(d / "b.txt")])
        return code, out.getvalue() + err.getvalue()

    def test_the_parser_reads_lines_and_missed_lines(self):
        rows = lc.parse_summary(summary(BASE))
        self.assertEqual(rows["a.rs"], (1000, 100))
        self.assertEqual(rows["TOTAL"], (1420, 140))
        self.assertNotIn("Filename", rows)

    def test_unchanged_coverage_passes(self):
        self.assertEqual(self.run_with(BASE)[0], 0)

    def test_a_total_drop_fails(self):
        code, out = self.run_with({"a.rs": (1000, 140), "b.rs": (400, 40), "tiny.rs": (20, 0)})
        self.assertEqual(code, 1)
        self.assertIn("total line coverage", out)

    def test_a_drop_within_the_slack_passes(self):
        # 1420 lines: one more missed line is 0.07 pt
        self.assertEqual(self.run_with({"a.rs": (1000, 101), "b.rs": (400, 40), "tiny.rs": (20, 0)})[0], 0)

    def test_one_file_falling_is_not_hidden_by_another_rising(self):
        # b.rs 90% -> 80% while a.rs rises enough that the total does not fall
        code, out = self.run_with({"a.rs": (1000, 50), "b.rs": (400, 80), "tiny.rs": (20, 0)})
        self.assertEqual(code, 1)
        self.assertIn("b.rs: line coverage 80.00%", out)
        self.assertNotIn("total line coverage", out.split("error")[-1] if "error" in out else "")

    def test_small_files_are_not_held_to_the_file_slack(self):
        code, out = self.run_with({"a.rs": (1000, 99), "b.rs": (400, 39), "tiny.rs": (20, 2)})
        self.assertEqual(code, 0, out)
        self.assertNotIn("tiny.rs: line coverage", out)

    def test_a_new_file_is_a_note(self):
        code, out = self.run_with({**BASE, "new.rs": (300, 300)}, base={**BASE})
        self.assertIn("new file new.rs", out)

    def test_nothing_compared_fails(self):
        code, out = self.run_with({"other.rs": (100, 0)})
        self.assertEqual(code, 1)
        self.assertIn("compared nothing", out)

    def test_a_summary_without_total_fails(self):
        d = Path(tempfile.mkdtemp())
        (d / "s.txt").write_text(HEADER + "a.rs  10  1  90.00%  5  0  100.00%  1000  100  90.00%  0 0 -\n", encoding="utf-8")
        (d / "b.txt").write_text(lc.baseline_text(lc.parse_summary(summary(BASE)), lc.TABLE_NAMES), encoding="utf-8")
        self.assertEqual(lc.main(["--summary", str(d / "s.txt"), "--baseline", str(d / "b.txt")]), 1)

    def test_write_then_check_round_trips(self):
        d = Path(tempfile.mkdtemp())
        (d / "s.txt").write_text(summary(BASE), encoding="utf-8")
        self.assertEqual(lc.main(["--summary", str(d / "s.txt"), "--baseline", str(d / "b.txt"), "--write"]), 0)
        self.assertEqual(lc.main(["--summary", str(d / "s.txt"), "--baseline", str(d / "b.txt")]), 0)

    def test_the_real_baseline_parses_and_has_a_total(self):
        rows = lc.parse_baseline(lc.BASELINE.read_text(encoding="utf-8"))
        self.assertIn("TOTAL", rows)
        self.assertGreater(len(rows), 100)
        self.assertEqual(lc.names_of(lc.BASELINE.read_text(encoding="utf-8")), lc.TABLE_NAMES)


NEW = ("lcov-lines", "ci-test")


def rows(files: dict[str, tuple[int, int]]) -> dict[str, tuple[int, int]]:
    return {**files, "TOTAL": (sum(n for n, _ in files.values()), sum(m for _, m in files.values()))}


class LineList(unittest.TestCase):
    """The weekly line list, against a baseline of its own counting and against others."""

    def go(self, now, base=BASE, names=NEW, known=NEW, there=(), more=(), kind="--lines"):
        d = Path(tempfile.mkdtemp())
        self.base = d / "b.txt"
        text = lc.baseline_text(rows(now), names or NEW)
        (d / "n.txt").write_text(text if names else text.split("\n", 2)[2], encoding="utf-8")
        text = lc.baseline_text(rows(base), known or NEW)
        self.base.write_text(text if known else text.split("\n", 2)[2], encoding="utf-8")
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err), mock.patch.object(lc, "source_is_there", side_effect=lambda n: n in there):
            code = lc.main([kind, str(d / "n.txt"), "--baseline", str(self.base), *more])
        return code, out.getvalue(), err.getvalue()

    def test_the_same_counting_is_judged(self):
        code, out, err = self.go(BASE)
        self.assertEqual((code, err), (0, ""))
        self.assertIn("compared: files 3", out)
        code, _, err = self.go({**BASE, "b.rs": (400, 49)})
        self.assertEqual(code, 1)
        self.assertIn("b.rs: line coverage 87.75%", err)

    def test_a_baseline_of_another_counting_or_without_a_name_is_not_judged(self):
        for known, word in ((None, "does not name its way of counting"), (lc.TABLE_NAMES, "names llvm-cov-table at the profile test"),
                            (("lcov-lines", "test"), "names lcov-lines at the profile test"),
                            (("llvm-cov-table", "ci-test"), "names llvm-cov-table at the profile ci-test")):
            with self.subTest(known):
                code, out, err = self.go(BASE, known=known)
                self.assertEqual(code, 1)
                self.assertIn("not judged: the baseline", err)
                self.assertIn(word, err)
                self.assertNotIn("compared: files", out)

    def test_the_table_is_not_judged_against_a_line_list(self):
        d = Path(tempfile.mkdtemp())
        (d / "s.txt").write_text(summary(BASE), encoding="utf-8")
        (d / "b.txt").write_text(lc.baseline_text(rows(BASE), NEW), encoding="utf-8")
        err = io.StringIO()
        with redirect_stdout(io.StringIO()), redirect_stderr(err):
            self.assertEqual(lc.main(["--summary", str(d / "s.txt"), "--baseline", str(d / "b.txt")]), 1)
        self.assertIn("not judged", err.getvalue())

    def test_what_moved_is_printed_when_nothing_is_judged(self):
        base = {"a.rs": (1000, 100), "b.rs": (400, 40), "edge.rs": (50, 0), "kept.rs": (100, 0), "gone.rs": (60, 0),
                "lost.rs": (60, 0), "small.rs": (49, 0), "still.rs": (20, 0)}
        now = {"a.rs": (1000, 100), "b.rs": (400, 49), "edge.rs": (100, 3), "kept.rs": (100, 2), "small.rs": (49, 1),
               "still.rs": (20, 0), "fresh.rs": (10, 0)}
        code, out, err = self.go(now, base, known=None, there=("lost.rs",))
        self.assertEqual(code, 1)
        self.assertEqual(out.splitlines(), [
            "total: 91.95% of 1739 lines -> 90.77% of 1679 lines (-1.18 pt); TO EXPLAIN: a fall of more than 0.2 pt",
            "files of 50 lines or more that are over 2.0 pt lower, each TO EXPLAIN: 2",
            "  b.rs: 90.00% of 400 lines -> 87.75% of 400 lines",
            "  edge.rs: 100.00% of 50 lines -> 97.00% of 100 lines",
            "files of the old baseline that are missing, each TO EXPLAIN: 2",
            "  gone.rs (its source is gone)",
            "  lost.rs (its source is there)",
            "files under 50 lines that fell: 1",
            "  small.rs: 100.00% of 49 lines -> 97.96% of 49 lines",
            "files that are new: 1"])
        self.assertIn("6 files set side by side above", err)

    def test_a_total_that_falls_by_less_needs_no_cause(self):
        for lost, word in ((19, False), (21, True)):
            _, out, _ = self.go({"a.rs": (10000, 100 + lost)}, {"a.rs": (10000, 100)}, known=None)
            self.assertEqual("TO EXPLAIN: a fall" in out, word, lost)

    def test_nothing_in_common_says_so(self):
        for known in (NEW, None):
            code, _, err = self.go({"other.rs": (10, 0)}, known=known)
            self.assertEqual(code, 1)
            self.assertIn("compared nothing", err)

    def test_a_file_missing_from_the_list_is_red_while_its_source_is_there(self):
        # covered as the whole is, so the total does not move
        base = {"a.rs": (1000, 100), "b.rs": (400, 40), "c.rs": (100, 10)}
        now = {"a.rs": (1000, 100), "b.rs": (400, 40)}
        code, _, err = self.go(now, base, there=("c.rs",))
        self.assertEqual((code, err), (1, "error: c.rs: in the baseline and not in the line list, and its source is still there\n"))
        code, out, err = self.go(now, base)
        self.assertEqual((code, err), (0, ""))
        self.assertIn("c.rs: in the baseline, its source is gone", out)

    def test_a_list_without_its_names_is_refused(self):
        for names in (None, lc.TABLE_NAMES):
            code, _, err = self.go(BASE, names=names, known=names)
            self.assertEqual(code, 1)
            self.assertIn("is not a line list", err)
        self.assertIsNone(lc.names_of("# counting: a\n# counting: b\n# profile: c\n"))
        self.assertIsNone(lc.names_of("# counting: a\n# profile:\n"))

    def test_write_records_the_names_and_nothing_else_writes(self):
        code, _, _ = self.go(BASE, known=None, more=("--write",))
        self.assertEqual((code, lc.names_of(self.base.read_text(encoding="utf-8"))), (0, NEW))
        self.go({"a.rs": (1000, 100)}, known=None)
        self.assertEqual(lc.parse_baseline(self.base.read_text(encoding="utf-8")), rows(BASE))

    def test_a_source_is_looked_for_below_src_and_the_root(self):
        self.assertTrue(lc.source_is_there("lib.rs") and lc.source_is_there("src/lib.rs"))
        self.assertFalse(lc.source_is_there("no_such.rs"))

    def test_the_weekly_baseline_still_holds_the_table_and_does_not_say_so(self):
        # the first line list is set beside it and not judged; new values are recorded by hand
        text = (lc.HERE / "line-coverage-baseline-full.txt").read_text(encoding="utf-8")
        self.assertIsNone(lc.names_of(text))
        self.assertEqual(lc.parse_baseline(text)["TOTAL"], (96819, 2162))


if __name__ == "__main__":
    unittest.main()
