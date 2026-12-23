"""Measure whether a killed child process leaves a cut coverage profile.

usage: prove_cut_profile.py BIN PROFDATA OUT [--runs 300] [--jobs 4] [--loads 0 4]

BIN is the instrumented lib test binary. One test is repeated, one directory per run,
with the profile name %p-%m, so every profile names the process that wrote it. The
processes of a run are the harness and the two children of the broker, nothing else.
Two arms of the SAME binary alternate: `kill` (the code as it is) and `wait`
(PROOF_NO_KILL: the children are waited for, never killed). The broker logs the pid of
each child and how it ended.

exit 0  shown: cut profiles in the kill arm, each one written by a child that ended by
        signal 9, and none in the wait arm
exit 3  no cut profile in the kill arm (not a disproof, the detectable rate is printed)
exit 4  a cut profile that a kill does not explain (the suspected cause is refuted or
        not the only one)
exit 1  invalid measurement (nothing compared, no instrumentation, a test not run)
"""
import argparse
import math
import os
import re
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

TEST = (
    "eulerian_grid::multigrid_decomposed::tests::"
    "a_rank_that_exits_before_reaching_the_broker_is_an_error_within_the_deadline"
)
ap = argparse.ArgumentParser()
ap.add_argument("bin")
ap.add_argument("profdata")
ap.add_argument("out")
ap.add_argument("--runs", type=int, default=300, help="runs of each arm at each load")
ap.add_argument("--jobs", type=int, default=4)
ap.add_argument("--loads", type=int, nargs="+", default=[0, 4], help="busy processes beside the runs")
a = ap.parse_args()
if a.runs < 1 or a.jobs < 1:
    sys.exit("invalid: at least one run and one job are needed")
out = Path(a.out).resolve()
out.mkdir(parents=True)  # must be new


def invalid(why):
    print("INVALID:", why, flush=True)
    sys.exit(1)


def readable(f):
    return subprocess.run([a.profdata, "show", str(f)], capture_output=True).returncode == 0


def env(d, **more):
    e = {k: v for k, v in os.environ.items() if not k.startswith("PROOF_")}
    return dict(e, LLVM_PROFILE_FILE=str(d / "%p-%m.profraw"), **more)


def one(job):
    """One run: (arm, run, error or None, [(pid, bytes, readable, how it ended)])"""
    load, arm, i = job
    d = out / f"load{load}-{arm}-{i:04}"
    d.mkdir()
    more = {"PROOF_REAP_LOG": str(d / "reap.log")}
    if arm == "wait":
        more["PROOF_NO_KILL"] = "1"
    p = subprocess.Popen(
        [a.bin, "--exact", TEST, "--test-threads=1"],
        env=env(d, **more), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
    )
    text = p.communicate()[0]
    if p.returncode != 0 or "1 passed" not in text:
        return arm, i, "the test did not pass: " + text[-600:], []
    log = d / "reap.log"
    ends = {}
    for line in log.read_text(encoding="utf-8").splitlines() if log.exists() else []:
        pid, how = line.split(" ", 1)
        ends[int(pid)] = how
    if len(ends) != 2:
        return arm, i, f"{len(ends)} children in the reap log, not 2", []
    ends[p.pid] = "harness"
    rows = []
    for f in sorted(d.glob("*.profraw")):
        pid = int(f.name.split("-")[0])
        rows.append((pid, f.stat().st_size, readable(f), ends.get(pid, "unknown process")))
    if (p.pid, True) not in [(r[0], r[2]) for r in rows]:
        return arm, i, f"no readable profile of the harness itself: {rows}", rows
    if all(r[2] for r in rows):
        shutil.rmtree(d)  # keep only the evidence
    return arm, i, None, rows


def signalled(how):
    """Whether the logged end of a child is signal 9 (raw wait status 9, or 137 with a core flag)"""
    return re.search(r"unix_wait_status\((9|137)\)", how) is not None


# 1. the instrumentation works and the reader refuses a cut file
d = out / "unkilled"
d.mkdir()


def child(_):
    t = time.monotonic()
    subprocess.run(
        [a.bin, "--exact", "no_test_has_this_name", "--test-threads=1"],
        env=env(d), stdout=subprocess.DEVNULL, check=True,
    )
    return time.monotonic() - t


with ThreadPoolExecutor(a.jobs) as ex:
    life = sorted(ex.map(child, range(40)))
good = sorted(d.glob("*.profraw"))
if len(good) != 40 or not all(map(readable, good)):
    invalid(f"40 unkilled children left {len(good)} profiles, all of them must be there and readable")
full = good[0].stat().st_size
half = out / "selfcheck.profraw"
half.write_bytes(good[0].read_bytes()[: full // 2])
if readable(half):
    invalid("the reader accepts a file cut in half")
print(f"unkilled children: 40 readable profiles, the first {full} bytes; life median {life[20]:.3f} s, max {life[-1]:.3f} s", flush=True)
whole = out / "whole.profraw"
shutil.copy(good[0], whole)
shutil.rmtree(d)

# 2. the two arms, alternating
total = {"kill": 0, "wait": 0}
cuts = []
problems = []
shown_merge = False
for load in a.loads:
    busy = [subprocess.Popen([sys.executable, "-c", "while True: pass"]) for _ in range(load)]
    seen = {arm: dict(runs=0, profiles=0, absent=0, killed=0, cut=0) for arm in total}
    try:
        with ThreadPoolExecutor(a.jobs) as ex:
            for arm, i, err, rows in ex.map(one, [(load, arm, i) for i in range(a.runs) for arm in total]):
                if err:
                    problems.append(err)
                    print(f"PROBLEM load {load} {arm} run {i}: {err}", flush=True)
                    continue
                s = seen[arm]
                s["runs"] += 1
                s["profiles"] += len(rows)
                s["absent"] += 3 - len(rows)
                for pid, size, ok, how in rows:
                    s["killed"] += signalled(how)
                    if ok:
                        continue
                    s["cut"] += 1
                    cuts.append((arm, how))
                    print(f"CUT load {load} {arm} run {i} pid {pid} {size} of {full} bytes, ended: {how}", flush=True)
                    if not shown_merge:
                        shown_merge = True
                        f = next((out / f"load{load}-{arm}-{i:04}").glob(f"{pid}-*.profraw"))
                        m = subprocess.run(
                            [a.profdata, "merge", "-sparse", str(whole), str(f), "-o", str(out / "merged")],
                            capture_output=True, text=True,
                        )
                        print(f"  merge of a whole profile and this one: exit {m.returncode}: {m.stderr.strip()}", flush=True)
    finally:
        for b in busy:
            b.kill()
            b.wait()
    for arm, s in seen.items():
        total[arm] += s["runs"]
        print(
            f"load {load} arm {arm}: runs {s['runs']}, profiles read {s['profiles']}, processes without a profile "
            f"{s['absent']}, profiles of children that ended by signal 9 {s['killed']}, cut {s['cut']}", flush=True,
        )

# 3. the verdict
if problems:
    invalid(f"{len(problems)} runs with a problem")
if min(total.values()) == 0:
    invalid("an arm has no run")
in_kill = [how for arm, how in cuts if arm == "kill"]
in_wait = [how for arm, how in cuts if arm == "wait"]
print(f"VERDICT INPUT: cut in kill arm {len(in_kill)} of {total['kill']} runs, in wait arm {len(in_wait)} of {total['wait']} runs")
if in_wait or not all(map(signalled, in_kill)):
    print("NOT EXPLAINED: a cut profile exists that no kill explains")
    sys.exit(4)
if not in_kill:
    print(f"NO CUT SEEN: a rate of {1 - 0.05 ** (1 / total['kill']):.2%} per run or more would have shown with 95% probability")
    sys.exit(3)
rate = len(in_kill) / total["kill"]
chance = math.exp(total["wait"] * math.log1p(-min(rate, 1 - 1e-12)))
print(f"SHOWN: every cut profile belongs to a child ended by signal 9; 0 in the wait arm would have probability {chance:.2g} at the kill arm's rate")
