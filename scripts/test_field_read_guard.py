#!/usr/bin/env python3
"""Tests of scripts/field_read_guard.py: the real tree is all listed, and a raw
read added anywhere in production code is a finding (a read in a test module or
a comment is not).

    python3 scripts/test_field_read_guard.py

Author: Moroya Sakamoto
"""
import pathlib
import sys
import tempfile
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import field_read_guard as g  # noqa: E402


def tree(files: dict[str, str]) -> pathlib.Path:
    root = pathlib.Path(tempfile.mkdtemp())
    for rel, text in files.items():
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text, encoding="utf-8")
    return root


GATED = """
pub fn read(f: &dyn SdfField) -> f32 {
    let _t = checked(f)?;
    f.distance(0.0, 0.0, 0.0)
}
"""


class FieldReadGuard(unittest.TestCase):
    def test_the_tree_is_listed_and_reads_something(self):
        found = g.scan()
        self.assertGreater(sum(found.values()), 50, "the scan found the field reads of src/")
        listed, gates, errors = g.read_list()
        self.assertEqual(errors, [])
        self.assertEqual(g.compare(found, listed), [])
        self.assertGreater(len(gates), 30, "the checked rows name their gates")
        self.assertEqual(g.check_gates(gates, g.scan_calls()), [])

    def test_every_listed_gate_is_a_finding_once_one_call_of_it_is_gone(self):
        _, gates, _ = g.read_list()
        calls = g.scan_calls()
        compared = 0
        for (file, fn), spec in gates.items():
            for one in spec.split(","):
                m = g.GATE.match(one)
                key = (m.group(1) or file, m.group(2) or fn, m.group(3))
                errors = g.check_gates(gates, {**calls, key: calls[key] - 1})
                self.assertTrue(any(f"{file} {fn}: its gate" in e for e in errors), key)
                compared += 1
        self.assertGreater(compared, 30)

    def test_a_row_whose_gate_is_not_in_the_function_is_a_finding(self):
        raw = GATED.replace("    let _t = checked(f)?;\n", "    // checked(f)?\n")
        gates = {("src/a.rs", "read"): "checked*1"}
        self.assertEqual(g.check_gates(gates, g.scan_calls(tree({"src/a.rs": GATED}))), [])
        errors = g.check_gates(gates, g.scan_calls(tree({"src/a.rs": raw})))
        self.assertEqual(len(errors), 1)
        self.assertIn("is called 0 time(s)", errors[0])

    def test_a_gate_in_a_caller_is_looked_for_there(self):
        helper = "fn raw(f: &dyn SdfField) -> f32 {\n    f.distance(0.0, 0.0, 0.0)\n}\n"
        caller = "fn entry(f: &dyn SdfField) -> f32 {\n    checked(f)?;\n    raw(f)\n}\n"
        here = {("src/a.rs", "raw"): "entry>checked*1"}
        there = {("src/a.rs", "raw"): "src/b.rs:entry>checked*1"}
        one = g.scan_calls(tree({"src/a.rs": helper + caller}))
        two = g.scan_calls(tree({"src/a.rs": helper, "src/b.rs": caller}))
        self.assertEqual(g.check_gates(here, one), [])
        self.assertEqual(g.check_gates(there, two), [])
        self.assertEqual(len(g.check_gates(here, two)), 2, "neither the gate nor the call")
        idle = g.scan_calls(tree({"src/a.rs": helper + caller.replace("    raw(f)\n", "    0.0\n")}))
        errors = g.check_gates(here, idle)
        self.assertEqual(len(errors), 1)
        self.assertIn("does not call it", errors[0])
        for bad in ("checked", "checked*0", "", "entry>"):
            self.assertEqual(len(g.check_gates({("src/a.rs", "raw"): bad}, one)), 1, bad)

    def test_a_raw_read_added_to_a_listed_function_is_a_finding(self):
        root = tree({"src/a.rs": GATED.replace("    f.distance(0.0, 0.0, 0.0)",
                                               "    f.normal(1.0, 0.0, 0.0);\n    f.distance(0.0, 0.0, 0.0)")})
        found = g.scan(root)
        self.assertEqual(found, {("src/a.rs", "read"): 2})
        errors = g.compare(found, {("src/a.rs", "read"): 1})
        self.assertEqual(len(errors), 1)
        self.assertIn("unlisted read", errors[0])

    def test_every_accessor_is_seen_raw_in_each_form(self):
        seen = 0
        for name in ("distance", "normal", "distance_and_normal", "step_limit",
                     "query_distance", "query_normal", "query_step_limit"):
            for call in (f"f.{name}(", f"SdfField::{name}(f, ", f"SdfQuery::{name}(f, "):
                text = f"pub fn raw(f: &dyn SdfField) -> f32 {{\n    {call}0.0, 0.0, 0.0)\n}}\n"
                errors = g.compare(g.scan(tree({"src/a.rs": text})), {})
                self.assertEqual(len(errors), 1, call)
                self.assertIn("unlisted read", errors[0])
                seen += 1
        self.assertEqual(seen, 21)

    def test_a_new_function_with_a_read_is_a_finding(self):
        root = tree({"src/a.rs": GATED + "\npub fn raw(f: &dyn SdfField) -> f32 {\n    f.query_distance(0.0, 0.0, 0.0)\n}\n"})
        errors = g.compare(g.scan(root), {("src/a.rs", "read"): 1})
        self.assertEqual(len(errors), 1)
        self.assertIn("src/a.rs raw", errors[0])

    def test_a_listed_read_that_is_gone_is_a_finding(self):
        errors = g.compare(g.scan(tree({"src/a.rs": GATED})), {("src/a.rs", "read"): 2})
        self.assertEqual(len(errors), 1)
        self.assertIn("update the list", errors[0])

    def test_reads_in_test_modules_and_comments_are_not_counted(self):
        text = GATED + """
// f.distance(1.0, 0.0, 0.0) in a comment
/// f.normal(1.0, 0.0, 0.0) in a doc comment
#[cfg(test)]
mod tests {
    fn t(f: &dyn SdfField) {
        let _ = f.distance(0.0, 0.0, 0.0);
        let _ = f.normal(0.0, 0.0, 0.0);
    }
}

#[cfg(all(test, feature = "std"))]
mod more {
    fn u(f: &dyn SdfField) {
        let _ = f.distance_and_normal(0.0, 0.0, 0.0);
    }
}
"""
        self.assertEqual(g.scan(tree({"src/a.rs": text})), {("src/a.rs", "read"): 1})

    def test_a_tree_with_no_read_finds_nothing(self):
        self.assertEqual(g.scan(tree({"src/a.rs": "pub fn f() {}\n"})), {})

    def test_list_rows_are_checked(self):
        root = tree({"l.tsv": "src/a.rs\tread\t1\tunknown\t-\tshort\nsrc/a.rs\tread\t0\tchecked\tc*1\ta long enough reason\n"
                              "src/a.rs\tnormal\t1\tother\tc*1\ta long enough reason\n"})
        _, _, errors = g.read_list(root / "l.tsv")
        self.assertEqual(len(errors), 4, errors)


if __name__ == "__main__":
    unittest.main()
