"""Oracles of scripts/downstream_refs.py.

run: python3 scripts/test_downstream_refs.py
"""
from __future__ import annotations

import importlib.util
import os
import subprocess
import tempfile
import unittest
from pathlib import Path

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("downstream_refs", os.path.join(HERE, "downstream_refs.py"))
dr = importlib.util.module_from_spec(spec)
spec.loader.exec_module(dr)


def refs_file(text: str) -> Path:
    d = Path(tempfile.mkdtemp())
    p = d / "downstream-refs"
    p.write_text(text, encoding="utf-8")
    return p


def git(d: Path, *args: str) -> str:
    env = {**os.environ, "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@t", "GIT_COMMITTER_NAME": "t",
           "GIT_COMMITTER_EMAIL": "t@t"}
    return subprocess.run(["git", "-C", str(d), *args], check=True, capture_output=True, text=True,
                          env=env).stdout.strip()


def rebased_consumer(partly: bool) -> Path:
    """main moved on, then took the branch's patch by a rebase (a new commit with the same
    diff); refs/remotes/origin/wip/x still names the original commit. `partly`: the branch has
    a second commit main did not take"""
    d = consumer(merged=False)
    git(d, "checkout", "-q", "-b", "rebased", "refs/remotes/origin/wip/x")
    git(d, "rebase", "-q", "main")
    git(d, "checkout", "-q", "main")
    git(d, "merge", "-q", "--ff-only", "rebased")
    git(d, "update-ref", "refs/remotes/origin/main", "main")
    if partly:
        git(d, "checkout", "-q", "refs/remotes/origin/wip/x")
        (d / "c").write_text("4")
        git(d, "add", "c")
        git(d, "commit", "-q", "-m", "a second consumer commit main does not have")
        git(d, "update-ref", "refs/remotes/origin/wip/x", "HEAD")
        git(d, "checkout", "-q", "main")
    return d


def consumer(merged: bool) -> Path:
    """a git dir with refs/remotes/origin/main and refs/remotes/origin/wip/x, the branch one
    commit past main's base; `merged`: main then takes the branch"""
    d = Path(tempfile.mkdtemp())
    git(d, "init", "-q", "-b", "main")
    (d / "a").write_text("1")
    git(d, "add", "a")
    git(d, "commit", "-q", "-m", "base")
    git(d, "checkout", "-q", "-b", "wip/x")
    (d / "a").write_text("2")
    git(d, "commit", "-q", "-am", "consumer side")
    git(d, "checkout", "-q", "main")
    if merged:
        git(d, "merge", "-q", "--ff-only", "wip/x")
    else:
        (d / "b").write_text("3")
        git(d, "add", "b")
        git(d, "commit", "-q", "-m", "main moved on")
    git(d, "update-ref", "refs/remotes/origin/main", "main")
    git(d, "update-ref", "refs/remotes/origin/wip/x", "wip/x")
    return d


class Read(unittest.TestCase):
    def test_an_absent_file_or_no_line_places_every_consumer_at_main(self):
        missing = Path(tempfile.mkdtemp()) / "none"
        for p in (missing, refs_file("# only a comment\n\n")):
            self.assertEqual(dr.read(p), {})
            self.assertEqual([dr.ref(k, p) for k in dr.LAYOUTS], ["main"] * 3)

    def test_a_line_names_the_branch_of_its_layout_only(self):
        p = refs_file("sdf wip/20261216-physics-6  # the SimulatedSdf side\ntrt wip/y\n")
        self.assertEqual(dr.ref("sdf", p), "wip/20261216-physics-6")
        self.assertEqual(dr.ref("trt", p), "wip/y")
        self.assertEqual(dr.ref("lol", p), "main")

    def test_malformed_lines_fail(self):
        for text in ("sdf\n", "sdf a b\n", "web wip/x\n", "sdf wip/x\nsdf wip/y\n", "sdf main\n",
                     "sdf -x\n", "sdf wip/../x\n", "sdf wip/x;rm\n", "sdf wip/x y\n"):
            with self.subTest(text=text), self.assertRaises(dr.RefsError):
                dr.read(refs_file(text))

    def test_an_unknown_layout_asked_for_fails(self):
        with self.assertRaises(dr.RefsError):
            dr.ref("web", refs_file(""))


class Landed(unittest.TestCase):
    def test_a_branch_not_yet_in_main_passes(self):
        p = refs_file("sdf wip/x\n")
        self.assertIsNone(dr.landed("sdf", consumer(merged=False), p))
        self.assertEqual(dr.main(["landed", "sdf", str(consumer(merged=False)), "--file", str(p)]), 0)

    def test_a_branch_already_in_main_fails_and_names_the_line(self):
        p = refs_file("sdf wip/x\n")
        why = dr.landed("sdf", consumer(merged=True), p)
        self.assertIsNotNone(why)
        self.assertIn("remove its line", why)
        self.assertEqual(dr.main(["landed", "sdf", str(consumer(merged=True)), "--file", str(p)]), 1)

    def test_a_branch_rebased_onto_a_moved_main_and_taken_fails(self):
        p = refs_file("sdf wip/x\n")
        d = rebased_consumer(partly=False)
        # the premise: the tip itself is not an ancestor of main
        r = subprocess.run(["git", "-C", str(d), "merge-base", "--is-ancestor",
                            "refs/remotes/origin/wip/x", "refs/remotes/origin/main"])
        self.assertEqual(r.returncode, 1)
        why = dr.landed("sdf", d, p)
        self.assertIsNotNone(why)
        self.assertIn("every patch", why)

    def test_a_branch_with_a_patch_main_lacks_still_passes(self):
        p = refs_file("sdf wip/x\n")
        self.assertIsNone(dr.landed("sdf", rebased_consumer(partly=True), p))

    def test_a_shallow_repository_cannot_decide(self):
        p = refs_file("sdf wip/x\n")
        src = consumer(merged=True)
        git(src, "branch", "-f", "wip/x", "refs/remotes/origin/wip/x")
        d = Path(tempfile.mkdtemp()) / "shallow"
        subprocess.run(["git", "clone", "-q", "--depth", "1", "--no-single-branch",
                        f"file://{src}", str(d)], check=True, capture_output=True)
        with self.assertRaises(dr.RefsError):
            dr.landed("sdf", d, p)

    def test_a_layout_the_file_does_not_name_has_nothing_to_check(self):
        p = refs_file("sdf wip/x\n")
        self.assertIsNone(dr.landed("trt", consumer(merged=True), p))

    def test_a_branch_not_fetched_fails_rather_than_passing(self):
        p = refs_file("sdf wip/other\n")
        with self.assertRaises(dr.RefsError):
            dr.landed("sdf", consumer(merged=False), p)
        self.assertEqual(dr.main(["landed", "sdf", str(consumer(merged=False)), "--file", str(p)]), 2)


class TheFileHere(unittest.TestCase):
    def test_the_file_of_this_repository_reads(self):
        refs = dr.read()
        self.assertTrue(set(refs) <= set(dr.LAYOUTS))
        self.assertEqual(dr.main(["--check"]), 0)


if __name__ == "__main__":
    unittest.main()
