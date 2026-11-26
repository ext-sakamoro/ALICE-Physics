"""Tests of scripts/wall_waits.py: the real list matches land.py, and each way the list can drift is a failure."""
from __future__ import annotations

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import wall_waits  # noqa: E402

SRC = '''import subprocess
LIMIT = 5
def a():
    subprocess.run(["git", "--version"], timeout=60)
def b(p):
    communicate_or_kill(p, LIMIT)
def c():
    subprocess.run(["true"], timeout=None)
'''


class Real(unittest.TestCase):
    def test_the_list_matches_land_py(self):
        compared, probs = wall_waits.check()
        self.assertEqual(probs, [])
        self.assertGreater(compared, 0, "nothing compared: the scan or the list is broken")

    def test_the_command_exits_0_on_the_real_tree(self):
        r = subprocess.run([sys.executable, str(HERE / "wall_waits.py")], capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)


class Scan(unittest.TestCase):
    def test_both_forms_are_seen_and_no_limit_is_not_one(self):
        self.assertEqual(sorted(wall_waits.scan(SRC)), [("a", "60"), ("b", "LIMIT = 5")])

    def test_a_name_resolves_to_its_value_and_a_parameter_stays_as_written(self):
        src = ("class L:\n    def __init__(self):\n        self.wait = 300\n"
               "    def f(self, p, timeout):\n        communicate_or_kill(p, self.wait)\n"
               "        communicate_or_kill(p, timeout)\n")
        self.assertEqual(sorted(wall_waits.scan(src)), [("f", "self.wait = 300"), ("f", "timeout")])


class Drift(unittest.TestCase):
    def tree(self, src: str, lst: str) -> tuple[Path, Path]:
        d = Path(tempfile.mkdtemp())
        self.addCleanup(lambda: __import__("shutil").rmtree(d, ignore_errors=True))
        (d / "scripts").mkdir()
        (d / "scripts" / "land.py").write_text(src, encoding="utf-8")
        (d / "scripts" / "wall-waits.txt").write_text(lst, encoding="utf-8")
        return d, d / "scripts" / "wall-waits.txt"

    GOOD = ("scripts/land.py\ta\t60\thang ceiling on a version call that uses almost no CPU\n"
            "scripts/land.py\tb\tLIMIT = 5\ta bounded read after the process tree was killed\n")

    def test_a_changed_value_behind_a_name_fails(self):
        root, lst = self.tree(SRC.replace("LIMIT = 5", "LIMIT = 1"), self.GOOD)
        compared, probs = wall_waits.check(root, lst)
        self.assertTrue(any(p.startswith("not listed: scripts/land.py b LIMIT = 1") for p in probs), probs)

    def test_a_listed_tree_is_clean(self):
        root, lst = self.tree(SRC, self.GOOD)
        self.assertEqual(wall_waits.check(root, lst), (2, []))

    def test_a_limit_not_listed_fails(self):
        root, lst = self.tree(SRC + "def d():\n    subprocess.run(['x'], timeout=30)\n", self.GOOD)
        compared, probs = wall_waits.check(root, lst)
        self.assertTrue(any(p.startswith("not listed: scripts/land.py d 30") for p in probs), probs)

    def test_a_listed_limit_no_longer_in_the_code_fails(self):
        root, lst = self.tree(SRC, self.GOOD + "scripts/land.py\tgone\t9\ta limit that was removed from the code\n")
        compared, probs = wall_waits.check(root, lst)
        self.assertTrue(any(p.startswith("listed but no longer in the code: scripts/land.py gone 9") for p in probs),
                        probs)

    def test_a_short_reason_and_a_line_listed_twice_fail(self):
        root, lst = self.tree(SRC, self.GOOD + "scripts/land.py\ta\t60\tshort\n")
        compared, probs = wall_waits.check(root, lst)
        self.assertTrue(any("shorter than" in p for p in probs), probs)
        self.assertTrue(any("listed twice" in p for p in probs), probs)

    def test_nothing_compared_exits_2(self):
        d = Path(tempfile.mkdtemp())
        self.addCleanup(lambda: __import__("shutil").rmtree(d, ignore_errors=True))
        (d / "scripts").mkdir()
        (d / "scripts" / "land.py").write_text("x = 1\n", encoding="utf-8")
        (d / "scripts" / "wall-waits.txt").write_text("# empty\n", encoding="utf-8")
        old_root, old_list = wall_waits.ROOT, wall_waits.LIST
        wall_waits.ROOT, wall_waits.LIST = d, d / "scripts" / "wall-waits.txt"
        try:
            rc = wall_waits.main([])
        finally:
            wall_waits.ROOT, wall_waits.LIST = old_root, old_list
        self.assertEqual(rc, 2)


if __name__ == "__main__":
    unittest.main()
