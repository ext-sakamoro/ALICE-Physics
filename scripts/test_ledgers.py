#!/usr/bin/env python3
"""Tests for scripts/ledgers.py: `--check` lists every stale file and every
failing check-only script in one run (not the first one only), restores the
tree, treats a missing tool as an error unless allowed, and fails when it
compares nothing. The real generators are replaced by small scripts in a
temporary tree."""
import contextlib
import io
import os
import re
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ledgers as g  # noqa: E402

PY = sys.executable


def tree() -> Path:
    root = Path(tempfile.mkdtemp(prefix="ledgers-"))
    # removed after this module's tests (the suite fails on anything left, see main)
    unittest.addModuleCleanup(shutil.rmtree, root, True)
    (root / "docs").mkdir()
    for name in ("a.md", "b.md", "c.md"):
        (root / "docs" / name).write_text("old\n", encoding="utf-8")
    (root / "w.py").write_text(
        "import sys, pathlib\npathlib.Path(sys.argv[1]).write_text(sys.argv[2] + '\\n')\n", encoding="utf-8")
    (root / "fail.py").write_text("import sys\nprint('table out of date', file=sys.stderr)\nsys.exit(1)\n",
                                  encoding="utf-8")
    (root / "ok.py").write_text("", encoding="utf-8")
    return root


def patched(root, writers, check_only=(), index=True, api=True, version=None, cbindgen=None):
    return [
        mock.patch.object(g, "GENERATED", ("docs/a.md", "docs/b.md", "docs/c.md")),
        mock.patch.object(g, "SEMI_GENERATED", ()),
        mock.patch.object(g, "WRITERS", writers),
        mock.patch.object(g, "OUTPUTS", {"a": ("docs/a.md",), "b": ("docs/b.md",), "c": ("docs/c.md",),
                                         "broken": (), "public API": (), "C header": ()}),
        mock.patch.object(g, "CHECK_ONLY", check_only),
        mock.patch.object(g, "INDEX", [PY, str(root / "ok.py")]),
        mock.patch.object(g, "have_index_tool", lambda: index),
        mock.patch.object(g, "have_public_api_tool", lambda r: api),
        mock.patch.object(g, "public_api_version", lambda r: g.PUBLIC_API_VERSION if version is None else version),
        mock.patch.object(g, "write_public_api", lambda r: None),
        mock.patch.object(g.c_header, "cbindgen_version",
                          lambda: g.CBINDGEN_VERSION if cbindgen is None else cbindgen),
        mock.patch.object(g.c_header, "write", lambda r: None),
    ]


def run_check(root, writers, check_only=(), index=True, api=True, allow=False, version=None, cbindgen=None):
    ps = patched(root, writers, check_only, index, api, version, cbindgen)
    for p in ps:
        p.start()
    try:
        return g.check(root, allow)
    finally:
        for p in ps:
            p.stop()


class Check(unittest.TestCase):
    def test_every_stale_file_is_listed_and_the_tree_is_restored(self):
        root = tree()
        writers = (
            ("a", [PY, str(root / "w.py"), str(root / "docs/a.md"), "new"], False),
            ("b", [PY, str(root / "w.py"), str(root / "docs/b.md"), "old"], False),
            ("c", [PY, str(root / "w.py"), str(root / "docs/c.md"), "newer"], True),
        )
        problems, skipped, compared = run_check(root, writers)
        stale = sorted(p.split(" ")[0] for p in problems)
        self.assertEqual(stale, ["docs/a.md", "docs/c.md"])
        self.assertEqual(skipped, [])
        self.assertEqual(compared, 3)
        for name in ("a.md", "b.md", "c.md"):
            self.assertEqual((root / "docs" / name).read_text(), "old\n", name)

    def test_current_files_pass(self):
        root = tree()
        writers = (("a", [PY, str(root / "w.py"), str(root / "docs/a.md"), "old"], False),)
        problems, _, _ = run_check(root, writers)
        self.assertEqual(problems, [])

    def test_every_failing_check_only_script_is_listed(self):
        root = tree()
        check_only = (("one", [PY, str(root / "fail.py")]), ("two", [PY, str(root / "ok.py")]),
                      ("three", [PY, str(root / "fail.py")]))
        problems, _, compared = run_check(root, (), check_only)
        self.assertEqual(len(problems), 2)
        self.assertIn("table out of date", problems[0])
        # no writer ran, so only the three check-only scripts were compared
        self.assertEqual(compared, 3)

    def test_a_missing_tool_fails_unless_allowed(self):
        root = tree()
        writers = (("c", [PY, str(root / "w.py"), str(root / "docs/c.md"), "new"], True),)
        problems, skipped, _ = run_check(root, writers, index=False, api=False)
        self.assertEqual(len(problems), 2)
        self.assertTrue(any("rust-analyzer" in p for p in problems))
        problems, skipped, _ = run_check(root, writers, index=False, api=False, allow=True)
        self.assertEqual(problems, [])
        self.assertEqual(len(skipped), 3)

    def test_a_failing_writer_is_reported_and_the_tree_restored(self):
        root = tree()
        writers = (("broken", [PY, str(root / "fail.py")], False),
                   ("a", [PY, str(root / "w.py"), str(root / "docs/a.md"), "new"], False))
        problems, _, _ = run_check(root, writers)
        self.assertEqual(len(problems), 2)
        self.assertEqual((root / "docs/a.md").read_text(), "old\n")

    def test_a_missing_ledger_is_reported_and_not_left_behind(self):
        root = tree()
        (root / "docs/b.md").unlink()
        writers = (("b", [PY, str(root / "w.py"), str(root / "docs/b.md"), "x"], False),)
        problems, _, compared = run_check(root, writers)
        self.assertEqual(len(problems), 1)
        self.assertIn("docs/b.md is missing", problems[0])
        self.assertFalse((root / "docs/b.md").exists())
        self.assertEqual(compared, 0)

    def test_files_of_skipped_writers_are_not_counted(self):
        root = tree()
        writers = (("a", [PY, str(root / "w.py"), str(root / "docs/a.md"), "old"], False),
                   ("c", [PY, str(root / "w.py"), str(root / "docs/c.md"), "new"], True))
        problems, skipped, compared = run_check(root, writers, index=False, api=False, allow=True)
        # only a ran: c's writer needs the index, which is missing
        self.assertEqual(problems, [])
        self.assertEqual(compared, 1)

    def test_the_outputs_table_matches_the_lists(self):
        files = {f for v in g.OUTPUTS.values() for f in v}
        self.assertEqual(files, set(g.GENERATED) | set(g.SEMI_GENERATED))
        self.assertEqual(set(g.OUTPUTS) - {"public API", "C header"}, {n for n, _, _ in g.WRITERS})

    def test_nothing_compared_fails(self):
        root = tree()  # the index and public API steps succeed; only the count is zero
        ps = patched(root, ())
        for p in ps:
            p.start()
        try:
            with mock.patch.object(g, "ROOT", root), mock.patch.object(g, "GENERATED", ()), \
                    mock.patch.object(sys, "argv", ["ledgers.py", "--check"]):
                self.assertEqual(g.main(), 1)
        finally:
            for p in ps:
                p.stop()

    def run_main(self, root, writers, argv, outputs=None, check_only=()):
        ps = patched(root, writers, check_only)
        if outputs is not None:
            ps.append(mock.patch.object(g, "OUTPUTS", outputs))
        for p in ps:
            p.start()
        out, err = io.StringIO(), io.StringIO()
        try:
            with mock.patch.object(g, "ROOT", root), mock.patch.object(sys, "argv", ["ledgers.py", *argv]), \
                    contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                return g.main(), out.getvalue(), err.getvalue()
        finally:
            for p in ps:
                p.stop()

    def test_the_plain_check_fails_unless_it_compared_every_listed_file_and_check(self):
        # c's writer runs and succeeds but the table gives it no file: nothing is stale, nothing
        # failed, and one listed file was never compared. The plain check (the full preflight's
        # and the CI job's line) is red on the count; the quick form, which may skip, is not
        root = tree()
        writers = tuple((n, [PY, str(root / "w.py"), str(root / f"docs/{n}.md"), "old"], False) for n in "abc")
        outputs = {"a": ("docs/a.md",), "b": ("docs/b.md",), "c": (), "public API": ()}
        check_only = (("ok", [PY, str(root / "ok.py")]),)
        rc, out, err = self.run_main(root, writers, ["--check"], outputs, check_only)
        self.assertEqual(rc, 1)
        self.assertIn("compared 3 of 4", err)
        rc, out, err = self.run_main(root, writers, ["--check", "--allow-missing-tools"], outputs, check_only)
        self.assertEqual(rc, 0)
        # every one compared: green, and the line says the count
        outputs["c"] = ("docs/c.md",)
        rc, out, err = self.run_main(root, writers, ["--check"], outputs, check_only)
        self.assertEqual((rc, err), (0, ""))
        self.assertIn("ledgers: 4 generated files and checks compared, 0 stale or failing", out)

    def test_another_version_of_the_public_api_tool_is_an_error_even_when_tools_may_be_missing(self):
        # the snapshot's text depends on the tool's version: another version is not a missing tool
        root = tree()
        writers = (("a", [PY, str(root / "w.py"), str(root / "docs/a.md"), "old"], False),)
        for allow in (False, True):
            problems, skipped, _ = run_check(root, writers, allow=allow, version="0.0.1")
            self.assertEqual(len(problems), 1, problems)
            self.assertIn("0.0.1", problems[0])
            self.assertIn(g.PUBLIC_API_VERSION, problems[0])
        problems, _, _ = run_check(root, writers)
        self.assertEqual(problems, [])

    def test_another_version_of_cbindgen_is_an_error_even_when_tools_may_be_missing(self):
        # the header's text depends on cbindgen's version: another version is not a missing tool
        root = tree()
        writers = (("a", [PY, str(root / "w.py"), str(root / "docs/a.md"), "old"], False),)
        for allow in (False, True):
            problems, _, _ = run_check(root, writers, allow=allow, cbindgen="0.0.1")
            self.assertEqual(len(problems), 1, problems)
            self.assertIn("0.0.1", problems[0])
            self.assertIn(g.CBINDGEN_VERSION, problems[0])
        # missing: an error for the full check and the quick one alike, naming the install line
        for allow in (False, True):
            problems, skipped, _ = run_check(root, writers, allow=allow, cbindgen="")
            self.assertEqual(len(problems), 1, problems)
            self.assertIn("C header: cbindgen not installed", problems[0])
            self.assertIn(f"cargo install cbindgen --locked --version {g.CBINDGEN_VERSION}", problems[0])
            self.assertEqual(skipped, [])

    def test_the_version_is_read_from_the_tool_line(self):
        self.assertEqual(g.version_of("cargo-public-api 0.52.0\n"), "0.52.0")
        self.assertEqual(g.version_of("cargo-public-api 0.52.0 (abc 2026-01-01)"), "0.52.0")
        self.assertEqual(g.version_of("error: no such command"), "")

    def test_pins_prints_the_two_pins_as_step_outputs(self):
        rc, out, err = self.run_main(tree(), (), ["--pins"])
        self.assertEqual((rc, err), (0, ""))
        self.assertEqual(out, f"nightly={g.NIGHTLY}\npublic_api={g.PUBLIC_API_VERSION}\n"
                              f"cbindgen={g.CBINDGEN_VERSION}\n")


class WorkflowPins(unittest.TestCase):
    """The pins live in scripts/ledgers.py: a workflow either reads them from `--pins` or
    carries the same literal (checked here), so the preflight and the CI cannot drift."""
    FLOWS = Path(__file__).resolve().parents[1] / ".github" / "workflows"

    def literals(self, text):
        nightly = re.findall(r"nightly-\d{4}-\d{2}-\d{2}", "\n".join(
            ln for ln in text.splitlines() if not ln.lstrip().startswith("#")))
        tool = re.findall(r"cargo install cargo-public-api\b[^\n]*--version (\S+)", text)
        return nightly, tool

    def test_every_literal_pin_in_a_workflow_is_the_pin_of_ledgers(self):
        seen = 0
        for f in sorted(self.FLOWS.glob("*.yml")):
            nightly, tool = self.literals(f.read_text(encoding="utf-8"))
            for n in nightly:
                self.assertEqual(n, g.NIGHTLY, f.name)
            for t in tool:
                if "${{" not in t:
                    self.assertEqual(t, g.PUBLIC_API_VERSION, f.name)
            seen += len(nightly) + len(tool)
        self.assertGreater(seen, 0)  # the snapshot job names both: none found means the scan broke

    def test_a_drifted_literal_is_seen(self):
        nightly, tool = self.literals(
            "      toolchain: nightly-2020-01-01\n      # nightly-2019-01-01 in a comment\n"
            "        run: cargo install cargo-public-api --locked --version 9.9.9\n")
        self.assertEqual((nightly, tool), (["nightly-2020-01-01"], ["9.9.9"]))

    def job(self):
        text = (self.FLOWS / "ci.yml").read_text(encoding="utf-8")
        m = re.search(r"^  ledgers:\n(.*?)(?=^  [A-Za-z0-9_-]+:\n|\Z)", text, re.S | re.M)
        self.assertIsNotNone(m, "ci.yml has no ledgers job")
        return m.group(1)

    def test_the_ci_job_runs_the_preflights_line_with_the_pins_of_ledgers(self):
        job = self.job()
        runs = re.findall(r"^\s+run: (.+)$", job, re.M)
        # the line the full preflight runs, with no flag that lets a tool be missing
        self.assertIn("python3 scripts/ledgers.py --check", runs)
        self.assertNotIn("--allow-missing-tools", job)
        self.assertIn('python3 scripts/ledgers.py --pins >> "$GITHUB_OUTPUT"', runs)
        self.assertIn("toolchain: ${{ steps.pins.outputs.nightly }}", job)
        self.assertIn("--version ${{ steps.pins.outputs.public_api }}", job)
        self.assertIn("cargo install cbindgen --locked --version ${{ steps.pins.outputs.cbindgen }}", job)
        self.assertIn("ALICE_REQUIRE_CBINDGEN: \"1\"", job)
        self.assertEqual(self.literals(job), ([], ["${{"]))  # no literal pin of its own
        # the snapshot is made on aarch64 Linux: the same runner class as the snapshot job
        self.assertIn("runs-on: ubuntu-24.04-arm", job)
        pre = (self.FLOWS.parents[1] / "scripts" / "preflight.sh").read_text(encoding="utf-8")
        self.assertIn("\n  python3 scripts/ledgers.py --check\n", pre)

    def test_land_uses_the_same_list(self):
        import land
        self.assertIs(land.GENERATED, g.GENERATED)
        self.assertIs(land.SEMI_GENERATED, g.SEMI_GENERATED)
        self.assertEqual(land.NIGHTLY, g.NIGHTLY)


def main() -> int:
    """the suite inside a temporary directory of its own (also the $TMPDIR of what it runs): a test
    that leaves a file or directory behind fails the run, naming it"""
    scratch = Path(tempfile.mkdtemp(prefix="test_ledgers-tests-"))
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
        print(f"test_ledgers: the tests left {len(left)} entries in the temporary directory: {', '.join(left[:10])}",
              file=sys.stderr)
        return 1
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
