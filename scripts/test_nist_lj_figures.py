#!/usr/bin/env python3
"""Tests for scripts/nist_lj_figures.py: nothing fetched, another archive or a missing file is
"not compared" and never a pass, and neither is a run that does not say it compared all eight.
No network and no compiler: both are replaced."""
import contextlib
import hashlib
import io
import os
import subprocess
import sys
import tarfile
import unittest
import urllib.error
from pathlib import Path
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import nist_lj_figures as g  # noqa: E402


def archive(names: list[str]) -> bytes:
    out = io.BytesIO()
    with tarfile.open(fileobj=out, mode="w:gz") as tar:
        for name in names:
            info = tarfile.TarInfo("./" + name)
            text = f"text of {name}".encode()
            info.size = len(text)
            tar.addfile(info, io.BytesIO(text))
    return out.getvalue()


class Test(unittest.TestCase):
    def call(self, data, pinned=None, said=g.DONE + "\n", code=0):
        """(exit code, printed, files the program was given); `data` is an archive or an error"""
        given = {}

        def run(command, **_):
            given.update({p.name: p.read_text(encoding="utf-8") for p in Path(command[-1]).iterdir()})
            return subprocess.CompletedProcess(command, code, stdout=said)

        def urlopen(*_, **__):
            if isinstance(data, Exception):
                raise data
            return contextlib.closing(io.BytesIO(data))

        if pinned is None:
            pinned = hashlib.sha256(data).hexdigest() if isinstance(data, bytes) else g.SHA256
        out = io.StringIO()
        with mock.patch.object(g.subprocess, "run", run), mock.patch.object(g.urllib.request, "urlopen", urlopen), \
                mock.patch.object(g, "SHA256", pinned), mock.patch.object(g.time, "sleep"), contextlib.redirect_stdout(out):
            rc = g.main([])
        return rc, out.getvalue(), given

    def test_all_eight_figures_pass_and_the_program_gets_the_four_files(self):
        rc, _, given = self.call(archive(g.FILES + ["metadata.README"]))
        self.assertEqual(rc, 0)
        self.assertEqual(given, {n: f"text of {n}" for n in g.FILES})

    def test_no_archive_is_not_compared(self):
        for error in (urllib.error.URLError("no route"), TimeoutError("late")):
            rc, printed, given = self.call(error)
            self.assertEqual((rc, given), (3, {}))
            self.assertIn("NOT COMPARED", printed)
            self.assertEqual(printed.count("try "), g.TRIES)

    def test_another_archive_is_not_compared(self):
        rc, printed, given = self.call(archive(g.FILES), pinned=g.SHA256)
        self.assertEqual((rc, given), (3, {}))
        self.assertIn("NOT COMPARED", printed)

    def test_an_archive_without_one_of_the_files_is_not_compared(self):
        rc, printed, given = self.call(archive(g.FILES[:3]))
        self.assertEqual((rc, given), (3, {}))
        self.assertIn(g.FILES[3], printed)

    def test_a_law_that_is_off_and_fewer_figures_fail(self):
        good = archive(g.FILES)
        self.assertEqual(self.call(good, code=1)[0], 1)
        nothing = "NOT COMPARED: no directory with the four files was given, so 0 figures were compared\n"
        for said in ("", nothing, "compared 7 figures, 7 agree, 7 missed with sigma off by 1/1000\n", "not " + g.DONE + "\n"):
            self.assertEqual(self.call(good, said=said)[0], 1, said)

    def test_the_program_prints_the_line_this_waits_for(self):
        text = (g.ROOT / "examples/nist_lj_figures.rs").read_text(encoding="utf-8")
        self.assertIn('"compared {compared} figures, {agree} agree, {seen} missed with sigma off by 1/1000"', text)
        self.assertIn("[compared, agree, seen] == [8; 3]", text)
        # the way without files must not hold the line, or it would pass for a comparison
        short = text[text.index("fn main"):].split("return Ok(());")[0]
        self.assertIn("NOT COMPARED", short)
        self.assertNotIn(g.DONE[:18], short)


if __name__ == "__main__":
    unittest.main()
