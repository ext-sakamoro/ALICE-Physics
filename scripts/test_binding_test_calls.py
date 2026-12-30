#!/usr/bin/env python3
"""Tests for scripts/binding_test_calls.py: the repository passes, a function that only the wasm
file calls is named, and what is no call (a comment, a string, an import, a module path, the
function itself) does not count as one."""
import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import binding_test_calls as g  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
CFG = '#[cfg(any(feature = "wasm", test))]\n'
WASM = "pub fn page() -> u8 { binding_api::shape(3) }\n"


def check(files: dict[str, str]) -> tuple[list[str], int]:
    root = Path(tempfile.mkdtemp(prefix="binding-test-calls-"))
    unittest.addModuleCleanup(shutil.rmtree, root, True)
    for rel, text in files.items():
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text, encoding="utf-8")
    return g.check(root)


def of(rest: str, fn: str = "pub(crate) fn shape(n: u8) -> u8 { n }\n", other: str = "") -> tuple[list[str], int]:
    return check({"src/binding_api.rs": CFG + fn + rest, "src/wasm.rs": WASM, "src/other.rs": other})


class BindingTestCalls(unittest.TestCase):
    def test_the_repository_passes(self):
        found, n = g.check(ROOT)
        self.assertEqual(found, [])
        self.assertGreater(n, 30)

    def test_a_function_only_the_page_calls_is_named(self):
        found, n = of("")
        self.assertEqual(n, 1)
        self.assertEqual(len(found), 1)
        self.assertIn("src/binding_api.rs:2: `shape`", found[0])

    def test_a_call_from_a_test_is_enough(self):
        for call in ("fn t() { assert_eq!(shape(3), 3); }", "fn t() { [1].map(shape); }"):
            self.assertEqual(of("mod tests { " + call + " }\n"), ([], 1), call)
        self.assertEqual(of("", other="fn t() { crate::binding_api::shape(3); }"), ([], 1))
        self.assertEqual(of("", other="fn t(w: W) { w.shape::<u8, _>(3); }"), ([], 1))

    def test_what_is_no_call_does_not_count(self):
        for text in (
            "// shape(3)\n",
            "/// [`shape`]\nfn t() {}\n",
            'fn t() { print("shape(3)"); }\n',
            'fn t() { print(r#"a "shape(3)" b"#); }\n',
            "use crate::shape;\n",
            "fn t() { shape::Kind::A; }\n",
            "fn t() { reshape(3); shape_of(3); }\n",
        ):
            self.assertEqual(len(of(text)[0]), 1, text)
        self.assertEqual(len(of("", other="fn shape() {}\nfn t() { shape(); }")[0]), 1)

    def test_a_function_that_calls_itself_does_not_count(self):
        fn = "pub(crate) fn shape(n: u8) -> u8 { if n > 0 { shape(n - 1) } else { 0 } }\n"
        self.assertEqual(len(of("fn t() {}\n", fn)[0]), 1)

    def test_other_attributes_and_forms_are_read(self):
        for fn in ("#[must_use]\npub(crate) fn shape(n: u8) -> u8 { n }\n", "fn shape(\n    n: u8,\n) -> u8 {\n    n\n}\n"):
            self.assertEqual(len(of("", fn)[0]), 1, fn)
        both = '#[cfg(any(test, feature = "python", feature = "wasm"))]\nfn shape() {}\n'
        self.assertEqual(len(check({"src/a.rs": both})[0]), 1)

    def test_other_items_and_public_functions_are_left_alone(self):
        self.assertEqual(check({"src/a.rs": CFG + "struct S { a: u8 }\n" + CFG + "pub fn f() {}\nfn g() {}\n"}), ([], 0))

    def test_no_function_compares_nothing(self):
        self.assertEqual(check({"src/a.rs": "fn f() {}\n"})[1], 0)


def main() -> int:
    """the suite inside a temporary directory of its own (also the $TMPDIR of what it runs): a test
    that leaves a file or directory behind fails the run, naming it"""
    scratch = Path(tempfile.mkdtemp(prefix="test_binding_test_calls-tests-"))
    old_tempdir, old_env = tempfile.tempdir, os.environ.get("TMPDIR")
    tempfile.tempdir = str(scratch)
    os.environ["TMPDIR"] = str(scratch)
    try:
        ok = unittest.main(exit=False).result.wasSuccessful()
        left = sorted(p.name for p in scratch.iterdir())
    finally:
        tempfile.tempdir = old_tempdir
        if old_env is None:
            os.environ.pop("TMPDIR", None)
        else:
            os.environ["TMPDIR"] = old_env
        shutil.rmtree(scratch, ignore_errors=True)
    if left:
        print(f"test_binding_test_calls: the tests left {len(left)} entries in the temporary directory: {', '.join(left[:10])}",
              file=sys.stderr)
        return 1
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
