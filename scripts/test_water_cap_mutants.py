#!/usr/bin/env python3
"""Tests of scripts/water_cap_mutants.sh's reading of the probe's exit codes, with a stand-in
probe (WATER_CAP_PROBE) that changes no file and exits with a scripted code.

  python3 scripts/test_water_cap_mutants.py

Author: Moroya Sakamoto
"""
from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
SCRIPT = HERE / "water_cap_mutants.sh"
MUTATIONS = 7  # the lib, lib_bounded and integ lines the script runs
BOUNDED = 2  # of them, the runs given a time bound

# exits with BOUNDED_RC when given --timeout and with OTHER_RC otherwise
FAKE = """import os, sys
rc = int(os.environ["BOUNDED_RC"] if "--timeout" in sys.argv else os.environ["OTHER_RC"])
print(f"PROBE|fake|exit {rc}")
sys.exit(rc)
"""


@unittest.skipUnless(os.name == "posix", "runs the bash script, which writes its logs under /tmp; "
                     "a Windows runner may resolve `bash` to another shell")
class WaterCapMutants(unittest.TestCase):
    def run_with(self, bounded_rc: int, other_rc: int) -> tuple[int, list[str]]:
        with tempfile.TemporaryDirectory() as d:
            fake = Path(d) / "fake_probe.py"
            fake.write_text(FAKE, encoding="utf-8")
            env = dict(os.environ, WATER_CAP_PROBE=str(fake), BOUNDED_RC=str(bounded_rc),
                       OTHER_RC=str(other_rc))
            r = subprocess.run(["bash", str(SCRIPT)], capture_output=True, text=True, env=env)
        lines = [ln for ln in r.stdout.splitlines() if ln.startswith("MUT|")]
        self.assertEqual(len(lines), MUTATIONS, r.stdout + r.stderr)
        return r.returncode, lines

    def test_every_mutation_killed_passes(self):
        rc, lines = self.run_with(0, 0)
        self.assertEqual(rc, 0)
        self.assertEqual(sum("|KILLED|" in ln for ln in lines), MUTATIONS, lines)

    def test_a_run_stopped_at_the_time_bound_is_timeout_and_fails_the_script(self):
        rc, lines = self.run_with(9, 0)
        self.assertNotEqual(rc, 0, "a TIMEOUT fails the run")
        timeouts = [ln for ln in lines if "|TIMEOUT|" in ln]
        self.assertEqual(len(timeouts), BOUNDED, lines)
        for ln in timeouts:
            self.assertNotIn("KILLED", ln)
            self.assertIn("|exit=9|", ln)
        self.assertEqual(sum("|KILLED|" in ln for ln in lines), MUTATIONS - BOUNDED, lines)

    def test_a_survivor_fails_the_script(self):
        rc, lines = self.run_with(0, 2)
        self.assertNotEqual(rc, 0)
        self.assertEqual(sum("|SURVIVED|" in ln for ln in lines), MUTATIONS - BOUNDED, lines)


if __name__ == "__main__":
    sys.exit(unittest.main(verbosity=1))
