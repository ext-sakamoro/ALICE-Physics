"""Measure that a child process which is waited for leaves no cut coverage profile.

usage: prove_cut_profile.py BIN PROFDATA OUT [--runs 300] [--jobs 4] [--loads 0 4]

BIN is the instrumented lib test binary. One test is repeated, one directory per run,
with the profile name %p-%m, so every profile names the process that wrote it. The
processes of a run are the harness and the two children of the broker, nothing else.
Two arms of the SAME binary alternate: `wait` (the code as it is) and `kill`
(PROOF_KILL_NOW: the immediate kill put back). The broker logs the pid of each child,
how it ended and how long the reap took. Then the test of the child that never dials
is run: its child is killed, and no cut profile may stay behind.

exit 0  no cut profile and no killed child in the wait arm, and cut profiles in the
        kill arm (so the measurement can see them), each by a child ended by signal 9
exit 3  no cut profile in the kill arm: the measurement could not have seen one
exit 4  a cut profile or a killed child in the wait arm, or one that no kill explains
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
    if arm == "kill":
        more["PROOF_KILL_NOW"] = "1"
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
        if pid == "reap_us":
            reap_us[load, arm].append(int(how))
            continue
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


NEVER = TEST.rsplit("::", 1)[0] + "::a_rank_that_never_dials_ends_the_broker_at_its_deadline"


def never(i):
    """The child that never leaves: the test passes, and only the harness has a profile, a whole one"""
    d = out / f"never-{i:03}"
    d.mkdir()
    log = d / "reap.log"
    p = subprocess.Popen(
        [a.bin, "--exact", NEVER, "--test-threads=1"],
        env=env(d, PROOF_REAP_LOG=str(log)), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
    )
    text = p.communicate()[0]
    names = [(int(f.name.split("-")[0]) == p.pid, readable(f)) for f in d.glob("*.profraw")]
    return p.returncode == 0 and "1 passed" in text, names, log.read_text(encoding="utf-8").split("\n") if log.exists() else [text[-600:]]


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

def lives(load):
    """Lives of children that nothing kills, beside the same load and as many jobs as the arms"""
    d = out / f"life-load{load}"
    d.mkdir()

    def child(_):
        t = time.monotonic()
        subprocess.run(
            [a.bin, "--exact", "no_test_has_this_name", "--test-threads=1"],
            env=env(d), stdout=subprocess.DEVNULL, check=True,
        )
        return time.monotonic() - t

    with ThreadPoolExecutor(a.jobs) as ex:
        t = sorted(ex.map(child, range(a.runs)))
    shutil.rmtree(d)
    print(f"load {load}: life of {len(t)} children: median {t[len(t) // 2]:.3f} s, max {t[-1]:.3f} s", flush=True)


# 2. the two arms, alternating
total = {"kill": 0, "wait": 0}
reap_us = {(load, arm): [] for load in a.loads for arm in total}
killed_in_wait = 0
cuts = []
problems = []
shown_merge = False
for load in a.loads:
    busy = [subprocess.Popen([sys.executable, "-c", "while True: pass"]) for _ in range(load)]
    seen = {arm: dict(runs=0, profiles=0, absent=0, killed=0, cut=0) for arm in total}
    try:
        lives(load)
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
        if arm == "wait":
            killed_in_wait += s["killed"] + s["absent"]
        us = reap_us[load, arm]
        print(f"load {load} arm {arm}: reap time of {len(us)} runs, max {max(us, default=0) / 1000:.3f} ms", flush=True)
        print(
            f"load {load} arm {arm}: runs {s['runs']}, profiles read {s['profiles']}, processes without a profile "
            f"{s['absent']}, profiles of children that ended by signal 9 {s['killed']}, cut {s['cut']}", flush=True,
        )

# 3. the child that never leaves
with ThreadPoolExecutor(a.jobs) as ex:
    rows = list(ex.map(never, range(20)))
for passed, names, log in rows:
    if not passed or names != [(True, True)]:
        problems.append(f"never-dialling child: passed {passed}, profiles {names}, log {log}")
        print("PROBLEM", problems[-1], flush=True)
print(f"never-dialling child: {len(rows)} runs, {sum(len(n) for _, n, _ in rows)} profiles, {sum(not ok for _, n, _ in rows for _, ok in n)} cut; first log {rows[0][2]}", flush=True)

# 4. the verdict
if problems:
    invalid(f"{len(problems)} runs with a problem")
if min(total.values()) == 0:
    invalid("an arm has no run")
in_kill = [how for arm, how in cuts if arm == "kill"]
in_wait = [how for arm, how in cuts if arm == "wait"]
print(f"VERDICT INPUT: cut in kill arm {len(in_kill)} of {total['kill']} runs, in wait arm {len(in_wait)} of {total['wait']} runs")
if in_wait or killed_in_wait or not all(map(signalled, in_kill)):
    print(f"RED: {len(in_wait)} cut profiles and {killed_in_wait} killed or missing children in the wait arm, or a cut that no kill explains")
    sys.exit(4)
if not in_kill:
    print(f"NO CUT SEEN: a rate of {1 - 0.05 ** (1 / total['kill']):.2%} per run or more would have shown with 95% probability")
    sys.exit(3)
rate = len(in_kill) / total["kill"]
chance = math.exp(total["wait"] * math.log1p(-min(rate, 1 - 1e-12)))
print(f"GREEN: no cut profile and no killed child in the wait arm; 0 there would have probability {chance:.2g} at the kill arm's rate")
