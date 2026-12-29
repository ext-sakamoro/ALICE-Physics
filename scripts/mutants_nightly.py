#!/usr/bin/env python3
"""The plan of the in-diff mutation runs of .github/workflows/quality-deep.yml: how many shards a night's diff
takes, which commit the diff starts from, and which ranges were set aside for the weekly run.

How many mutants one job gets through in its time limit depends on that night's tests (11-17 to 11-21: 115-180
outcomes in 270 min at -j 2; 11-22, with a 155 s build and a 264 s test run unmutated: 73 of 96, the job was
stopped). So the plan job runs the unmutated baseline of each axis first and a shard is given what fits in the
limit at the slowest measured mutant (`per_from_baseline`); a night's plan is cut into such shards, at most CAP
per axis. A night whose plan is larger than CAP shards is not run: it is recorded as `over-cap` with its range
base..head and its counts, and the weekly run tests that range (without the cap). Every plan writes a record
(`mutants-record.json`, uploaded as an artifact of the run); nothing is committed. A night whose range is larger
than one matrix is recorded `oversize` (not run, not set aside, the base stays) and a plan step that fails or is
cancelled before it writes its record gets a `stopped` one from the step after it (it moves no base and carries
no range): until 2026-12-02 both left no record and every later night named them as gaps. The oversize night
then cuts its range (`split`): at the furthest first-parent commit whose range from the base one matrix holds,
each candidate counted on its own tree (scripts/mutants_probe.sh); it plans base..that commit on that commit's
tree as a piece of a dispatch is planned, and its record's head is the next night's base (`remainder` names the
rest, which the next night plans). A range whose first commit alone is larger than a matrix cannot be cut and
stays `oversize`. The record of a run is read from every page of its artifacts.

The base of a night's diff is the head of the latest earlier nightly run that is either

  * measured: its record says `accepted` and every shard job it planned ended its `Measured` step with
    success (every planned mutant of the shard has an outcome; a missed mutant does not change this), or
    its record says `empty` (the diff held no mutant), or
  * over-cap: its range is carried to the weekly run.

A run that was cancelled, whose unmutated tree failed, or that has a killed or unmeasured shard does not
move the base: its lines are in the next night's diff again. With no such run in the window the night has no
base: the plan fails with that reason and nothing is tested (there is no base by the clock: until 2026-11-25
the base was then the commit of 25 hours ago, and the lines between the last measured head and that commit
were tested by no run). The way on is a dispatch with `diff_base` and `set_aside`: it tests nothing, records
base..head as an open range for the weekly run (kind `aside`), and its head is the base of the next night.

A scheduled run that left no record does not move the base either, and it is named: the plan of a night reads
the scheduled runs created after the run its base comes from (`gaps`), and each one that has ended without a
record is an error line with its range (tonight's base .. that run's head). The night goes on, since its diff
holds those lines, and ends red (exit 6 of `gaps`, a step of its own after the record is uploaded). Until
2026-11-28 nothing said so for as long as the window held a base: the first word was "no base" when the last
record left the window (run 45733166591 of 11-26: 29 runs read, 7 with a record). The red ends by itself the
night a later record becomes the base. A run read without its event is an error, never "no gap".

A base inside the dated debt row (scripts/mutants-age-debt.txt, `debt_floor`) moves to the row's head: the
lines up to it are the debt, held to the row's date by the age job, and the nights measure the lines after it.
The `anchor` a range is set aside from moves the same way. A base before the row's base is an error.

A night's record is trusted as a base only when its own base came from a record (`base_from`) and it names
the run that gave it (`base_run`; a record from before that field is read by the `run N` its `base_reason`
starts with): one planned on a base by the clock is passed over, so is one that names no run, and so is one
whose base was the head of such a record. A named run that has left the window is not judged. The reason
printed with the base says how many were passed over.

A range can be set aside only from where the tested lines end: the `diff_base` of an aside dispatch must be
the last trusted head (`anchor`: the base a night would take, or, when no night gives one, the head of the
latest weekly run whose every core shard ran to its end) or an ancestor of it; the plan step checks that with
git and refuses a later one, since the lines between the two would be in no night's diff and in no range.
When the window gives neither, the anchor is the committed starting point, scripts/mutants-anchor.txt: one
commit and the reason it was chosen, changed only by a reviewed landing. It is read last, never in place of
a record of the window; without the file, or with one that does not hold exactly one commit, there is no
anchor (exit 3 / an error).

A range may end before HEAD: an aside dispatch with `diff_head` records diff_base..diff_head, so a range too
large for one matrix is recorded in pieces, oldest first (each piece starts at the anchor the piece before
it made). The head of the latest piece is the next night's base, so the pieces are recorded up to HEAD
before the next night.

An over-cap range stays open until a weekly run whose record lists it has every shard job of that range
measured. Open ranges are carried in every nightly and weekly record (`open`), so one does not leave with the
window; the carried list is read from the latest such record (a pull request's or a plain diff_base dispatch's
record carries none and is passed over). A range
that has been open for more than MAX_AGE_DAYS fails the weekly run's age job. A record that is listed but
expired or unreadable is an error (exit 2), never "no open range".

    mutants_nightly.py fetch --repo OWNER/REPO --self RUN_ID --out runs.json
    mutants_nightly.py base  --runs runs.json                         # prints the base sha, then the id of the
                                                                      # run that gave it; exit 3 = no base
    mutants_nightly.py anchor --runs runs.json [--start FILE]         # the last trusted head; exit 3 = none
    mutants_nightly.py gaps  --runs runs.json                         # exit 6 = a scheduled run since the base
                                                                      # left no record (one error line each)
    mutants_nightly.py plan  --mode nightly|pr|aside --base-from record|pull-request|dispatch \\
        --runs runs.json --base B --head H --count default=N --count features=M --per default=P --per features=Q \\
        --out-record R --out-matrix M                                 # exit 5 = over the cap
    mutants_nightly.py per   --out mutants.out                        # the shard size from a baseline
    mutants_nightly.py weekly --runs runs.json --head H --now ISO --count default=N --count features=M \\
        --per default=P --per features=Q --out-record R --out-matrix M   # exit 5 = the core plan is over the cap
    mutants_nightly.py core-jobs --record R                           # the ratchet's count of output directories
    mutants_nightly.py age   --record R --now ISO [--debt FILE]       # exit 1 = a range open for too long, or the
                                                                      # debt row past its date

Author: Moroya Sakamoto
"""
from __future__ import annotations

import argparse
import io
import json
import re
import shlex
import subprocess
import sys
import time
import zipfile
from datetime import datetime, timedelta, timezone
from pathlib import Path

STOP_S = 270 * 60    # the `timeout ... 270m` around cargo mutants in the shard step
JOBS = 2             # its `-j 2`
# a mutant against the unmutated baseline of its own run, the slowest measured: build 232 s on 155 s (run
# 44989179739, 11-22), test 2.6x (nightlies 11-10 to 11-20, the spread in the shard step's comment)
BUILD_SLOW = 1.5
TEST_SLOW = 2.6
# for a range recorded without its measure (a record written before 2026-11-23): what the 11-22 baseline
# (155 s build + 264 s test) gives
PER_UNMEASURED = 34
CAP = 8              # shards per feature axis in one night
MAX_AGE_DAYS = 8     # an over-cap range older than this fails the weekly age job
WINDOW_DAYS = 21     # how far back the runs are read (the record artifacts are kept 30 days)
AXES = {"default": "", "features": "parallel,gpu-solver-bridge,simd"}
# the weekly core shards are sized like a night's (`per_from_baseline`, from the weekly plan job's baseline of
# the core files). Until 2026-11-23 they were 16 an axis whatever the baseline: with 25 s build + 4 s test
# (11-08, 260 mutants a shard) every shard ended in 46-170 min; with 85 s + 13 s (11-15 and 11-22, 304 a shard,
# after the mutants moved to the opt-level 2 profile) one shard of 32 ended, in 243 min, and the others were
# stopped at the job limit. The cap is what WEEKLY_PARALLEL jobs at a time end in WEEKLY_BUDGET_H, the time
# from the weekly start to the next nightly, when every job runs to JOB_MIN; a larger core plan is not run and
# the weekly plan fails with the counts. The cap counts the core jobs only: the ranges set aside and the other
# weekly jobs (Miri, loom, bench, the ignored tests, coverage) use the same runners, so a week at the cap that
# also takes ranges can run past the next nightly, which then waits in the group (it is not replaced or lost).
# WEEKLY_PARALLEL 6 and the cap it gives are for the baseline of 2026-11 (85 s build + 13 s test, the opt-level 2
# profile the two slow self-contact sweeps of the lib suite made necessary): when the mutants are back on the
# cheaper profile, derive both again from the new baseline (4 jobs at a time is the number to return to).
WEEKLY_BUDGET_H = 48
WEEKLY_PARALLEL = 6  # `max-parallel` of the shard matrix in a weekly run
NIGHTLY_PARALLEL = 4  # and in any other run
JOB_MIN = 280        # a shard job: the 270 min stop and the setup around it


def core_cap(axes: int) -> int:
    """the core shards an axis may take in a weekly run that tests the core of `axes` axes: what WEEKLY_PARALLEL
    jobs at a time end in WEEKLY_BUDGET_H when every job runs to JOB_MIN, shared by the axes"""
    if axes <= 0:
        raise ValueError(f"a weekly run tests the core of at least one axis, not {axes}")
    return (WEEKLY_BUDGET_H * 60 // JOB_MIN) * WEEKLY_PARALLEL // axes


CORE_CAP = core_cap(len(AXES))   # a run that tests both axes (a dispatch without a scope)
# Since 2026-12-09 each scheduled weekly run tests the core of one axis: the core of 4751 mutants an axis took 45 and
# 46 shards (124 s build + 43 s test a mutant's baseline), over the cap of 30 a two-axis run has, and longer shards do
# not help (the work is per mutant: about 71-75 runner-hours a week at any stop the job limit allows). One axis a run
# has the cap of 60 and ends in about 37 h. The schedule says which axis (the workflow's `on.schedule`); a weekly run
# names its axes in its record, and the nights' anchor is a head every axis was measured at (`anchor`).
WEEKLY_AXIS = {"30 17 * * 6": "default", "0 15 * * 2": "features"}
RECORD_ARTIFACT = "mutants-record"
RECORD_FILE = "mutants-record.json"
MEASURED_STEP = "Measured (every planned mutant of this shard has an outcome)"
# how the name of a core shard job's mutants step starts (the rest names the shard): the step ends in success
# when cargo-mutants ran the shard to its end (missed mutants are the ratchet's, not this step's), and fails
# when the shard was stopped at the limit or the unmutated tree failed
CORE_STEP = "Mutants (weekly = core "
START_FILE = Path(__file__).resolve().parent / "mutants-anchor.txt"   # the committed starting point
CARRYING = ("nightly", "weekly", "aside")   # the record kinds whose `open` list is the carried list
# what the plan step is told about where the base came from, and the one each mode takes
BASE_FROM = {"nightly": ("record",), "pr": ("pull-request", "dispatch"), "aside": ("dispatch",)}
BY_THE_CLOCK = "falling back to the commit of"   # in the base_reason of a record planned on a base by the clock
EVENTS = ("schedule", "workflow_dispatch")   # the runs that are read back (a pull request's run is never a base)
# the entries one matrix holds (GitHub's limit for a job matrix): a run whose matrix has more does not start,
# and says nothing. No plan is written with more: a weekly plan leaves the ranges that do not fit this week
# open (oldest first are taken, the others are named as deferred and stay in the open list), and a range that
# is larger than a matrix by itself is refused where it would be recorded (it could run in no week)
MATRIX_MAX = 256
MAX_PAGES = 10       # of 100 runs per event: more than this in the window is an error, not a cut
OVER_CAP, NO_BASE, ERROR, GAP = 5, 3, 2, 6
GH_WAITS = (5, 20)    # seconds before the second and the third try of a call whose connection was lost
# what gh and the Go network code under it print when no answer came
LOST_CONNECTION = re.compile(r"stream error|\bEOF\b|connection re(?:set|fused)|broken pipe|time(?:d )?out|error connecting to|"
                             r"network is unreachable|temporary failure in name resolution|http2: ", re.I)
STOPPED = "stopped"   # the state of the record a run gets when its plan ended without writing one


class RecordError(Exception):
    """a record that exists but cannot be read"""


def per_from_baseline(build_s: float, test_s: float) -> int:
    """the mutants one shard job is given: what fits between the baseline and the stop when every mutant
    builds and tests as slowly as the slowest measured one (a missed mutant runs the whole test set)"""
    if build_s <= 0 or test_s <= 0:
        raise ValueError(f"baseline build {build_s} s / test {test_s} s: not a measurement")
    each = (BUILD_SLOW * build_s + TEST_SLOW * test_s) / JOBS
    left = STOP_S - build_s - test_s
    if left < each:
        raise ValueError(f"the unmutated baseline takes {build_s:.0f} s build + {test_s:.0f} s test: not one mutant "
                         f"({each:.0f} s) fits in the {STOP_S} s of a shard job")
    return int(left // each)


def read_baseline(out: Path) -> tuple[float, float]:
    """(build seconds, test seconds) of the unmutated baseline of a cargo-mutants output directory"""
    root = out / "mutants.out" if (out / "mutants.out").is_dir() else out
    result = json.loads((root / "outcomes.json").read_text(encoding="utf-8"))
    base = [o for o in result.get("outcomes", []) if o.get("scenario") == "Baseline"]
    if len(base) != 1 or base[0].get("summary") != "Success":
        raise ValueError(f"{root}: the unmutated baseline did not succeed "
                         f"({[o.get('summary') for o in base] or 'no baseline outcome'})")
    took = {p.get("phase"): float(p.get("duration", 0)) for p in base[0].get("phase_results", [])
            if p.get("process_status") == "Success"}
    if set(took) != {"Build", "Test"}:
        raise ValueError(f"{root}: the baseline has phases {sorted(took)}, not Build and Test")
    return took["Build"], took["Test"]


def per_of(o: dict) -> dict[str, int]:
    """the shard size per axis a recorded range was planned with"""
    per = o.get("per") or {}
    return {a: int(per.get(a, PER_UNMEASURED)) for a in AXES}


def shards_for(count: int, per: int) -> int:
    """the number of shards a plan of `count` mutants takes (0 for an empty plan)"""
    if count < 0 or per <= 0:
        raise ValueError(f"count {count} / per {per}")
    return -(-count // per)


def range_id(base: str, head: str) -> str:
    return f"{base[:12]}..{head[:12]}"


def diff_job_label(base: str, head: str, shard: int, of: int, axis: str) -> str:
    return f"in-diff {range_id(base, head)} shard {shard}/{of}, {axis}"


def measured(run: dict, base: str, head: str, jobs: int) -> bool:
    """whether every one of the `jobs` shard jobs of base..head in this run ended its Measured step with success"""
    tag = f"in-diff {range_id(base, head)} "
    mine = [j for j in run.get("jobs", []) if tag in j.get("name", "")]
    if jobs <= 0 or len(mine) != jobs:
        return False
    return all(any(s.get("name") == MEASURED_STEP and s.get("conclusion") == "success" for s in j.get("steps", []))
               for j in mine)


def core_axes(rec: dict) -> tuple[str, ...]:
    """the axes whose core a weekly record planned: its `axes`, or (a record written before 2026-12-09, when every
    weekly run tested both) the axes of its counts"""
    core = rec.get("core") or {}
    named = core.get("axes") or list(core.get("counts") or {})
    return tuple(a for a in AXES if a in named)


def core_measured(run: dict) -> tuple[str, ...]:
    """the axes whose core a weekly run tested (empty when it tested none): the plan was accepted (not over the
    cap) and every core shard job it planned ran its mutants step to the end"""
    rec = run.get("record") or {}
    if rec.get("kind") != "weekly" or rec.get("state") != "accepted":
        return ()
    jobs = (rec.get("core") or {}).get("jobs", 0)
    mine = [j for j in run.get("jobs", []) if "(core shard " in j.get("name", "")]
    if jobs <= 0 or len(mine) != jobs:
        return ()
    if all(any(s.get("name", "").startswith(CORE_STEP) and s.get("conclusion") == "success" for s in j.get("steps", []))
           for j in mine):
        return core_axes(rec)
    return ()


def check_records(runs: list[dict]) -> None:
    bad = [f"run {r.get('id')}: {r['record_error']}" for r in runs if r.get("record_error")]
    if bad:
        raise RecordError("; ".join(bad))


def by_time(runs: list[dict]) -> list[dict]:
    return sorted(runs, key=lambda r: r.get("created_at", ""), reverse=True)


def source_run(rec: dict) -> int | None:
    """the run whose record gave this record its base: the record's `base_run`; for a record from before that
    field (it has no `base_from` either), the `run N ...` its base_reason starts with. None = it names none"""
    if "base_from" in rec or "base_run" in rec:
        run = rec.get("base_run")
        return run if isinstance(run, int) and not isinstance(run, bool) else None
    m = re.match(r"run (\d+) ", rec.get("base_reason") or "")
    return int(m.group(1)) if m else None


def trusted(run: dict, by_id: dict[int, dict]) -> bool:
    """whether a night's record may be a base: its own base came from a record, and that record (when it is
    still in the window) may be a base too. A record from before `base_from` is read by its base_reason."""
    seen = set()
    while True:
        rec = run.get("record") or {}
        if rec.get("kind") == "aside":
            return True
        if rec.get("kind") != "nightly" or run.get("id") in seen:
            return False
        seen.add(run.get("id"))
        if BY_THE_CLOCK in (rec.get("base_reason") or "") or rec.get("base_from", "record") != "record":
            return False
        named = source_run(rec)
        if named is None:   # (a base no run is named for: nothing says a record gave it)
            return False
        src = by_id.get(named)
        if src is None:   # (the base came from a run that has left the window)
            return True
        run = src


def pick_base(runs: list[dict]) -> tuple[str | None, str]:
    """(the head of the latest nightly run that measured or was set aside, why); None = no such run"""
    sha, why, _ = pick(runs)
    return sha, why


def read_start(path: Path) -> tuple[str, str] | None:
    """(commit, reason) of the committed starting point; None when there is no file. One line that is not a
    comment: 40 hex digits, a tab, the reason. Anything else is an error, never "no starting point"."""
    if not path.is_file():
        return None
    lines = [ln for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip() and not ln.startswith("#")]
    if len(lines) != 1:
        raise RecordError(f"{path.name} holds {len(lines)} line(s) that are not comments: exactly one commit is the starting point")
    sha, tab, reason = lines[0].partition("\t")
    if not re.fullmatch(r"[0-9a-f]{40}", sha) or not tab or len(reason.strip()) < 40:
        raise RecordError(f"{path.name}: the line is not `<40 hex digits><TAB><the reason, 40 characters or more>`")
    return sha, reason.strip()


def anchor(runs: list[dict], start: Path | None = None) -> tuple[str | None, str]:
    """(the last trusted head, why): the base a night would take; with none, the head of the latest weekly run
    that tested its core (core_measured: one over the cap, cancelled or with a stopped shard tested nothing at
    its head, and is passed over with a count); with none of those, the committed starting point of `start`.
    A range is set aside from here or from an ancestor of it"""
    sha, why, _ = pick(runs)
    if sha:
        return sha, why
    passed = 0
    latest: dict[str, dict] = {}   # the latest weekly run that measured each axis' core
    for r in by_time(runs):
        rec = r.get("record")
        if not rec or rec.get("kind") != "weekly":
            continue
        axes = core_measured(r)
        if not axes:
            passed += 1
            continue
        for a in axes:
            latest.setdefault(a, r)
        if set(latest) == set(AXES):
            # every axis measured: the anchor is the head of the oldest of those runs (the lines after it were
            # not tested on that run's axis), which is this one
            others = sorted({x["id"] for x in latest.values()} - {r["id"]})
            return rec["head"], (f"{why}; run {r['id']} is the latest weekly run that measured its core"
                                 + (f" (with the later run(s) {others}, every axis)" if others else "")
                                 + (f" ({passed} later weekly run(s) passed over: core not measured)" if passed else ""))
    measured = ", ".join(a + " by run " + str(latest[a]["id"]) for a in AXES if a in latest)
    why = f"{why}, and no weekly run in the window measured its core ({passed} weekly record(s) read)" + (
        f" on every axis (measured: {measured})" if latest else "")
    began = read_start(start) if start is not None else None
    if began:
        return began[0], f"{why}; the committed starting point ({start.name}: {began[1]})"
    return None, why + ("" if start is None else f", and {start.name} is not there")


def pick(runs: list[dict]) -> tuple[str | None, str, int | None]:
    """(sha, why, the id of the run whose record gave it) of pick_base"""
    check_records(runs)
    skipped = passed = 0
    by_id = {r.get("id"): r for r in runs}

    def said(why: str) -> str:
        return why + (f" ({passed} later night(s) passed over: planned on a base no record gave)" if passed else "")

    for r in by_time(runs):
        rec = r.get("record")
        if not rec or rec.get("kind") not in ("nightly", "aside"):
            continue
        if rec.get("state") == STOPPED:   # (its plan wrote nothing: no base, its lines are in the next diff)
            skipped += 1
            continue
        if rec["kind"] == "aside":
            return rec["head"], said(f"run {r['id']} set its range aside for the weekly run (a dispatch)"), r["id"]
        if not trusted(r, by_id):
            passed += 1
            continue
        state = rec.get("state")
        if state == "over-cap":
            return rec["head"], said(f"run {r['id']} set its range aside for the weekly run (over the cap)"), r["id"]
        if state == "empty":
            return rec["head"], said(f"run {r['id']} had no mutant in its diff"), r["id"]
        if state == "accepted" and measured(r, rec["base"], rec["head"], rec.get("jobs", 0)):
            return rec["head"], said(f"run {r['id']} measured every shard"), r["id"]
        skipped += 1
    return None, (f"no nightly run in the window measured ({skipped} unmeasured, {passed} planned on a base no "
                  f"record gave, {len(runs)} run(s) read)"), None


def gaps(runs: list[dict]) -> tuple[list[dict], str]:
    """(the scheduled runs that ended without a record after the run tonight's base comes from, oldest first;
    the line of what was compared). Each is {id, created_at, conclusion, head, base}: `base` is tonight's base,
    so base..head are the lines that run was to test. With no base, every such run of the window, `base` None.
    A run that has not ended is counted and not judged; a run read without its event is an error. A run that
    ended with no job (counted from the API's job list, not from the record) took nothing: it is counted and
    is no gap, and its lines stay in the range the next night plans from the same base; a run without a
    record read without its job list is an error"""
    sha, _, src = pick(runs)
    odd = [r.get("id") for r in runs if r.get("event") not in EVENTS]
    if odd:
        raise RecordError(f"{len(odd)} run(s) were read without a known event (the first: run {odd[0]}): which of "
                          "them were scheduled is not known")
    since = next(r["created_at"] for r in runs if r.get("id") == src) if sha else None
    later = sorted((r for r in runs if r["event"] == "schedule" and (since is None or r["created_at"] > since)),
                   key=lambda r: r["created_at"])
    running = [r for r in later if r.get("conclusion") is None]
    ended = [r for r in later if r.get("conclusion") is not None and not r.get("record")]
    # the jobs are listed from the API, apart from the record: a run that never got a runner (queued, then
    # cancelled: run 49750008072 of 12-16, `jobs: []`) has no step that could write a record, and took nothing
    unlisted = [r.get("id") for r in ended if not isinstance(r.get("jobs"), list)]
    if unlisted:
        raise RecordError(f"{len(unlisted)} run(s) without a record were read without their jobs (the first: run "
                          f"{unlisted[0]}): whether they took anything is not known")
    untaken = [r for r in ended if not r["jobs"]]
    found = [{"id": r["id"], "created_at": r["created_at"], "conclusion": r["conclusion"], "head": r["head_sha"], "base": sha}
             for r in ended if r["jobs"]]
    where = f"since run {src}" if sha else "in the window (no base)"
    return found, (f"compared: scheduled runs {where}: {len(later)}, not ended: {len(running)}, "
                   f"without a job: {len(untaken)}, without a record: {len(found)}")


def gap_line(g: dict) -> str:
    said = f"run {g['id']} (scheduled, created {g['created_at']}, ended {g['conclusion']}) left no record: "
    if g["base"]:
        return said + (f"the lines of {range_id(g['base'], g['head'])} were its to test and no record of that night "
                       "says what became of them")
    return said + f"its head was {g['head'][:12]}, and no record gives a base its range could start from"


def open_ranges(runs: list[dict]) -> list[dict]:
    """the over-cap ranges no weekly run has measured: those of the records in the window and those the latest
    record carries, oldest first"""
    check_records(runs)
    found: dict[str, dict] = {}
    ordered = by_time(runs)
    for r in ordered:   # (the carried list of the latest nightly or weekly record: a pr record carries none)
        rec = r.get("record")
        if rec and rec.get("kind") in CARRYING and rec.get("state") != STOPPED:   # (a stopped plan carried nothing)
            for o in rec.get("open", []):
                found.setdefault(range_id(o["base"], o["head"]), dict(o))
            break
    for r in ordered:
        rec = r.get("record")
        if rec and (rec.get("kind"), rec.get("state")) in (("nightly", "over-cap"), ("aside", "set-aside")):
            found.setdefault(range_id(rec["base"], rec["head"]),
                             {"base": rec["base"], "head": rec["head"], "counts": rec["counts"],
                              **({"per": rec["per"]} if rec.get("per") else {}), "since": r["created_at"]})
    for r in ordered:
        rec = r.get("record")
        if not rec or rec.get("kind") != "weekly":
            continue
        for t in rec.get("taken", []):
            rid = range_id(t["base"], t["head"])
            if rid in found and measured(r, t["base"], t["head"], t.get("jobs", 0)):
                del found[rid]
    return sorted(found.values(), key=lambda o: o["since"])


def parse_time(s: str) -> datetime:
    return datetime.fromisoformat(s.replace("Z", "+00:00"))


def stale(ranges: list[dict], now: str, max_age_days: int = MAX_AGE_DAYS) -> list[dict]:
    limit = parse_time(now) - timedelta(days=max_age_days)
    return [o for o in ranges if parse_time(o["since"]) < limit]


# --- the dated debt row (scripts/mutants-age-debt.txt) ----------------------------------------------------------
#
# The lines from the committed starting point to a later commit may be declared one debt: a single row of base,
# head, until and the reason. An open range that lies inside it (by git ancestry) is not red for its age while the
# row is due, and the row itself is red once it is past its until, whether or not anything inside it is still
# open: so the part of the debt no record names (no range was recorded for it, so it has no clock) is held to the
# date too. The age limit of every other range stays MAX_AGE_DAYS; the table has no column that changes it. The
# debt is paid by a reviewed landing that removes the row. `until` is a time in UTC, or PENDING while the cost
# that sets it is not measured yet, and PENDING is red after PENDING_UNTIL.
PENDING = "pending pass-2 cost"
PENDING_UNTIL = "2026-12-12T14:59:59Z"   # 2026-12-12 23:59 JST: a row still pending after this is red
DEBT_FILE = Path(__file__).resolve().parent / "mutants-age-debt.txt"


def read_debt(path: Path, start: str) -> list[dict]:
    """the rows of the debt table (at most one); `start` is the committed starting point, where a row has to begin.
    No file, a malformed row or a second row is an error, never "no debt"."""
    if not path.is_file():
        raise RecordError(f"{path.name} is not there: the age job reads the debt table, an empty one when there is no debt")
    rows = []
    for ln in path.read_text(encoding="utf-8").splitlines():
        if not ln.strip() or ln.startswith("#"):
            continue
        cols = ln.split("\t")
        if len(cols) != 4:
            raise RecordError(f"{path.name}: a row is `<base><TAB><head><TAB><until><TAB><reason>`, got {len(cols)} column(s)")
        base, head, until, reason = cols
        if not (re.fullmatch(r"[0-9a-f]{40}", base) and re.fullmatch(r"[0-9a-f]{40}", head)) or base == head:
            raise RecordError(f"{path.name}: base and head are two different commits of 40 hex digits")
        if base != start:
            raise RecordError(f"{path.name}: the row starts at {base[:12]}, not at the committed starting point "
                              f"{start[:12]}: a debt row covers the lines from there only")
        if until != PENDING:
            if not re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ", until):
                raise RecordError(f"{path.name}: until is a UTC time like 2026-12-12T14:59:59Z or {PENDING!r}, got {until!r}")
            parse_time(until)
        if len(reason.strip()) < 40:
            raise RecordError(f"{path.name}: the reason is 40 characters or more")
        rows.append({"base": base, "head": head, "until": until, "reason": reason.strip()})
    if len(rows) > 1:
        raise RecordError(f"{path.name} holds {len(rows)} rows: the debt is one range")
    return rows


def git_ancestor(a: str, b: str) -> bool:
    """whether commit a is b or an ancestor of it, in the repository of the working directory. A commit that is
    not there (a shallow checkout) is an error, never "not an ancestor"."""
    r = subprocess.run(["git", "merge-base", "--is-ancestor", a, b], capture_output=True, text=True, check=False)
    if r.returncode in (0, 1):
        return r.returncode == 0
    raise RecordError(f"git merge-base --is-ancestor {a[:12]} {b[:12]}: {r.stderr.strip() or f'exit {r.returncode}'}"
                      " (the job needs the full history: checkout with fetch-depth 0)")


def debt_due(row: dict, now: str) -> str | None:
    """why the row is past its date; None while it is not"""
    if row["until"] == PENDING:
        if parse_time(now) > parse_time(PENDING_UNTIL):
            return f"its until is still {PENDING!r} after {PENDING_UNTIL}: write the date the measured cost gives"
        return None
    if parse_time(now) > parse_time(row["until"]):
        return f"it was due {row['until']}"
    return None


def debt_floor(sha: str, rows: list[dict], ancestor=git_ancestor) -> tuple[str, str | None]:
    """(the base of a night's diff, what the debt row did to it): a base inside the debt row moves to the row's
    head, so the nights measure the lines after it while the lines in it are the dated debt; the debt row and the
    nights' diffs then meet at that head, with no gap and no overlap. A base at or after the row's head is kept.
    A base that is not after the row's base would leave the lines between it and the row in no range: an error."""
    for row in rows:
        if ancestor(row["head"], sha):
            return sha, None
        if not ancestor(row["base"], sha):
            raise RecordError(f"the base {sha[:12]} is not after the debt row's base {row['base'][:12]}: the lines "
                              f"between them would be in no night's diff and not in the debt row")
        return row["head"], (f"moved from {sha[:12]} to the head of the debt row {range_id(row['base'], row['head'])} "
                             f"(scripts/{DEBT_FILE.name}): the lines up to it are the dated debt")
    return sha, None


def age(ranges: list[dict], now: str, rows: list[dict], ancestor=git_ancestor) -> tuple[list[str], str]:
    """(the error lines, the line of what was compared) of the age job"""
    errors = []
    for row in rows:
        if not ancestor(row["base"], row["head"]):
            raise RecordError(f"debt row {range_id(row['base'], row['head'])}: its base is not an ancestor of its head")
        why = debt_due(row, now)
        if why:
            errors.append(f"debt row {range_id(row['base'], row['head'])} ({row['reason']}) is past its date: {why}")
    old = stale(ranges, now)
    held = 0
    for o in old:
        inside = [r for r in rows if ancestor(r["base"], o["base"]) and ancestor(o["head"], r["head"])]
        if inside and not debt_due(inside[0], now):
            held += 1
            continue
        errors.append(f"range {range_id(o['base'], o['head'])} (counts {o['counts']}) has been open since "
                      f"{o['since']}: more than {MAX_AGE_DAYS} days without a weekly run measuring it"
                      + (" (inside the debt row, which is past its date)" if inside else ""))
    return errors, (f"compared: open ranges {len(ranges)}, older than {MAX_AGE_DAYS} days {len(old)}, "
                    f"held by the debt row {held}, debt rows {len(rows)}")


def diff_entries(base: str, head: str, counts: dict[str, int], per: dict[str, int]) -> list[dict]:
    out = []
    for axis, features in AXES.items():
        n = shards_for(counts.get(axis, 0), per[axis])
        out += [{"kind": "diff", "shard": k, "of": n, "features": features, "base": base, "head": head,
                 "label": diff_job_label(base, head, k, n, axis),
                 "artifact": f"mutants-diff-{base[:12]}-{head[:12]}-{k}-{axis}"} for k in range(n)]
    return out


def nightly_record(mode: str, base: str, head: str, counts: dict[str, int], carried: list[dict], why: str,
                   per: dict[str, int], cap: int = CAP, base_from: str | None = None,
                   base_run: int | None = None, remainder: str | None = None) -> tuple[dict, list[dict]]:
    """(the record of a nightly / pr / aside plan, its matrix entries); `per` is the shard size of each axis
    that has a mutant, from that axis' baseline of tonight. An aside plan has no entry whatever its size: its
    range is for the weekly run."""
    base_from = base_from or BASE_FROM[mode][0]
    if base_from not in BASE_FROM[mode]:
        raise ValueError(f"a {mode} plan takes its base from {' or '.join(BASE_FROM[mode])}, not from {base_from}")
    if (base_from == "record") != (base_run is not None):
        raise ValueError("a base a record gave names the run of that record (--base-run), and no other base names one: "
                         f"base from {base_from}, run {base_run}")
    unknown = sorted(set(counts) - set(AXES))
    if unknown or set(counts) != set(AXES):
        raise ValueError(f"counts must name exactly {sorted(AXES)}, got {sorted(counts)}")
    unmeasured = sorted(a for a in AXES if counts[a] > 0 and a not in per)
    if unmeasured or set(per) - set(AXES):
        raise ValueError(f"an axis with mutants needs its shard size: missing {unmeasured}, got {sorted(per)}")
    per = {a: int(per.get(a, PER_UNMEASURED)) for a in AXES}
    shards = {a: shards_for(counts[a], per[a]) for a in AXES}
    if sum(counts.values()) == 0:
        state, entries = "empty", []
    elif mode == "aside":
        jobs = len(diff_entries(base, head, counts, per))
        if jobs > MATRIX_MAX:
            raise ValueError(f"{range_id(base, head)} takes {jobs} jobs ({shards}), more than the {MATRIX_MAX} a matrix "
                             "holds: no weekly run could take it. Record it in pieces (a nearer diff_base for each)")
        state, entries = "set-aside", []
    elif max(shards.values()) > cap:
        jobs = len(diff_entries(base, head, counts, per))
        # (no weekly run could take it as one range: it is not set aside, the base stays, and the night is
        # recorded as `oversize` and ends red. Until 2026-12-02 such a night raised before its record was
        # written, so it read as a run that left no record: runs 46088855323 and 46601716170)
        state, entries = ("oversize" if mode == "nightly" and jobs > MATRIX_MAX else "over-cap"), []
    else:
        state, entries = "accepted", diff_entries(base, head, counts, per)
    rec = {"v": 1, "kind": mode, "state": state, "base": base, "head": head, "base_from": base_from,
           "base_run": base_run, "base_reason": why, "counts": counts,
           "per": per, "shards": shards, "jobs": len(entries), "open": carried}
    if remainder is not None:
        # (a piece of a night's range one matrix could not hold: head..remainder is the next night's diff, since
        # this record's head is the next base. It is not in `open`: a range there is the weekly run's, and these
        # lines are planned again by the next night)
        if mode != "nightly" or remainder == head:
            raise ValueError(f"a remainder is the rest of a night's range after its piece, got mode {mode}, head {head[:12]}")
        rec["remainder"] = {"base": head, "head": remainder}
    return rec, entries


def jobs_of(counts: dict[str, int], per: dict[str, int]) -> int:
    """the matrix entries a range of these counts takes at these shard sizes"""
    return sum(shards_for(counts.get(a, 0), int(per.get(a, PER_UNMEASURED))) for a in AXES)


def split_point(commits: list[str], probe, per: dict[str, int], limit: int = MATRIX_MAX) -> tuple[str | None, dict, list[str]]:
    """(mid, its counts, the lines of what was probed): the furthest of `commits` (the first-parent commits after a
    night's base, oldest first, the last one its head) whose range from the base takes at most `limit` matrix
    entries, the head excluded (its range is the one that did not fit). `probe(commit)` gives the counts of
    base..commit. A binary search: a later commit can hold fewer mutants than an earlier one (lines removed), so
    the commit found is one that fits, the furthest when the counts grow with the range; every answer is probed,
    none is assumed. None when the first commit alone does not fit (its range cannot be cut by commits)"""
    if len(commits) < 2:
        return None, {}, [f"{len(commits)} commit(s) in the range: there is no commit to cut it at"]
    lo, hi, best, said = 0, len(commits) - 2, None, []
    while lo <= hi:
        i = (lo + hi) // 2
        counts = probe(commits[i])
        jobs = jobs_of(counts, per)
        said.append(f"{commits[i][:12]} ({i + 1} of {len(commits)}): {counts}, {jobs} jobs")
        if jobs <= limit:
            best, lo = (commits[i], counts), i + 1
        else:
            hi = i - 1
    if best is None:
        return None, {}, said
    return best[0], best[1], said


def core_entries(head: str, shards: dict[str, int]) -> list[dict]:
    return [{"kind": "core", "shard": k, "of": shards[a], "features": f, "base": "", "head": head,
             "label": f"core shard {k}/{shards[a]}, {a}",
             "artifact": f"mutants-out-{k}-{'default' if a == 'default' else 'parallel'}"}
            for a, f in AXES.items() if a in shards for k in range(shards[a])]


def weekly_record(head: str, ranges: list[dict], now: str, counts: dict[str, int], per: dict[str, int],
                  cap: int | None = None) -> tuple[dict, list[dict]]:
    """(the record of a weekly plan, its matrix entries): the core shards of the axes `counts` names, sized by
    `per` (each axis' baseline of this run) for its core mutants, and every open range. A core plan over `cap`
    shards on an axis (by default `core_cap` of the number of axes) has no core entry and the state `over-cap`;
    the open ranges are still taken."""
    axes = [a for a in AXES if a in counts]
    if not axes or set(counts) != set(axes) or set(per) != set(counts):
        raise ValueError(f"the core counts and shard sizes must name the same axes, one or more of {sorted(AXES)}, "
                         f"got {sorted(counts)} / {sorted(per)}")
    if min(counts.values()) <= 0:
        raise ValueError(f"an axis has no core mutant to test (counts {counts}): nothing would be compared")
    cap = core_cap(len(axes)) if cap is None else cap
    shards = {a: shards_for(counts[a], per[a]) for a in axes}
    over = max(shards.values()) > cap
    entries = [] if over else core_entries(head, shards)
    core_jobs = len(entries)
    if core_jobs > MATRIX_MAX:
        raise ValueError(f"the core plan takes {core_jobs} jobs, more than the {MATRIX_MAX} a matrix holds")
    taken, deferred, oversize = [], [], []
    for o in ranges:   # (oldest first)
        mine = diff_entries(o["base"], o["head"], o["counts"], per_of(o))
        if not mine:
            raise ValueError(f"open range {range_id(o['base'], o['head'])} has no mutant to test (counts {o['counts']})")
        if len(mine) > MATRIX_MAX:
            # no weekly run can take it. The plan goes on without it (the core and the other ranges are
            # tested) and ends red naming it; it stays open, so the age job counts it too
            oversize.append({"base": o["base"], "head": o["head"], "jobs": len(mine)})
            continue
        if len(entries) + len(mine) > MATRIX_MAX:
            deferred.append({"base": o["base"], "head": o["head"], "jobs": len(mine)})
            continue
        entries += mine
        taken.append({"base": o["base"], "head": o["head"], "jobs": len(mine)})
    rec = {"v": 1, "kind": "weekly", "state": "over-cap" if over else "accepted", "head": head,
           "core": {"axes": axes, "counts": counts, "per": per, "shards": shards, "jobs": core_jobs, "cap": cap},
           "taken": taken,
           "deferred": deferred, "oversize": oversize,
           "open": ranges, "stale": [range_id(o["base"], o["head"]) for o in stale(ranges, now)]}
    return rec, entries


NIGHTLY_CRON = "30 17 * * 1-5"   # the schedule of the nights (any other schedule is the weekly run)


def mode_of(event: str, schedule: str, set_aside: str, diff_base: str) -> str:
    """the mode the plan step gives a run, from what the run was started with (the step's own if-chain, without
    its refusals): for the record of a plan that stopped before it said its mode"""
    if set_aside == "true":
        return "aside"
    if event == "pull_request" or diff_base:
        return "pr"
    return "nightly" if schedule == NIGHTLY_CRON else "weekly"


def stopped_record(mode: str, head: str, outcome: str, now: str) -> dict:
    """the record of a run whose plan step ended without writing one (it failed or was cancelled): it moves no
    base, carries no range and closes none (`pick` and `open_ranges` pass it over), and it says what became of
    the night: nothing was tested, the lines stay in the next night's diff. Until 2026-12-02 such a run left no
    record, and every later night named it as a gap"""
    if mode not in BASE_FROM and mode != "weekly":
        raise ValueError(f"not a mode of the plan: {mode!r}")
    if outcome not in ("failure", "cancelled"):
        raise ValueError(f"a plan that ended {outcome!r} writes its own record: a stopped record is for failure or cancelled")
    return {"v": 1, "kind": mode, "state": STOPPED, "head": head, "base": None, "outcome": outcome, "since": now,
            "jobs": 0, "open": []}


# --- reading the runs (the only part that talks to GitHub) -----------------------------------------------------

SELECT_NAMES = ("features", "tests", "skip")   # what a plan must name for a test run to be selected


def select(tools: Path, root: Path, diff: Path, features: str, out: Path, label: str, summary: str | None = None) -> dict[str, str]:
    """The test run of the diff of the tree `root`: the features, the test targets and the tests left out, as the
    words the mutants step passes on, from the plan script in `tools` (the run's own scripts: a range tested at
    another head is not planned by that head's script, which may name less). A plan that fails, is not a plan, or
    leaves one of the names out is an error that says which range, which script and what is missing: an empty
    selection would test the range with fewer tests and say nothing."""
    script = tools / "mutants_in_diff_plan.py"
    cmd = [sys.executable, str(script), str(diff), "--features", features, "--out", str(out), "--root", str(root)]
    if summary:
        cmd += ["--summary", summary]
    r = subprocess.run(cmd, capture_output=True, text=True, check=False)
    sys.stderr.write(r.stderr)
    if r.returncode != 0:
        raise ValueError(f"{label}: the plan script {script} exited {r.returncode}: no test run is selected")
    try:
        plan = json.loads(r.stdout)
    except json.JSONDecodeError:
        plan = None
    if not isinstance(plan, dict):
        raise ValueError(f"{label}: the plan script {script} printed no plan ({r.stdout.strip()[:80]!r}): no test run is selected")
    missing = [k for k in SELECT_NAMES
               if not isinstance(plan.get(k), list) or not all(isinstance(v, str) for v in plan[k])]
    if missing:
        raise ValueError(f"{label}: the plan of {script} does not name its {', '.join(missing)} (a list of names "
                         f"each): no test run is selected")
    return {"plan": r.stdout.strip(),
            "features": ",".join(plan["features"]),
            "tests": " ".join("--cargo-arg=--test=" + t for t in plan["tests"]),
            "skips": " ".join("--skip " + t for t in plan["skip"])}


def connection_lost(err: str) -> bool:
    """whether a failed `gh api` got no answer, or a 5xx one: the same call can succeed a moment later. An answer
    with another status is GitHub's refusal and stays one, whatever words its text holds"""
    status = re.search(r"\(HTTP (\d{3})\)", err)
    return status[1].startswith("5") if status else bool(LOST_CONNECTION.search(err))


def gh_api(args: list[str]) -> bytes:
    """what `gh api` answered. A call whose connection was lost is made again after each of GH_WAITS (run
    52620718194, 2026-12-30: one cancelled stream among some hundred calls ended the plan of a night)"""
    for wait in (*GH_WAITS, None):
        got = subprocess.run(["gh", "api", *args], capture_output=True)
        if got.returncode == 0:
            return got.stdout
        err = got.stderr.decode("utf-8", "replace").strip()
        if not connection_lost(err):
            raise RuntimeError(f"gh api {' '.join(args)}: {err[:300]}")
        if wait is not None:
            print(f"gh api {' '.join(args)}: {err[:200]}; asked again in {wait} s", file=sys.stderr)
            time.sleep(wait)
    raise RuntimeError(f"gh api {' '.join(args)}: the connection failed {len(GH_WAITS) + 1} times, last: {err[:300]}")


def gh_json(args: list[str]):
    return json.loads(gh_api(args))


def list_artifacts(repo: str, run_id: int, api=None) -> list[dict]:
    """every artifact of one run, every page followed: a weekly run that takes open ranges uploads more than one
    page (run 46198884164, 11-28: 179 artifacts, the record on page 2, and until 2026-12-02 only page 1 was read,
    so that run was named as one that left no record). More than MAX_PAGES pages is an error, not a cut"""
    api = api or gh_json
    out = []
    for page in range(1, MAX_PAGES + 2):
        if page > MAX_PAGES:
            raise RuntimeError(f"run {run_id} has more than {MAX_PAGES * 100} artifacts: its record may not have been read")
        got = api([f"repos/{repo}/actions/runs/{run_id}/artifacts?per_page=100&page={page}"]).get("artifacts", [])
        out += got
        if len(got) < 100:
            return out
    raise AssertionError("unreachable")


def read_record(repo: str, run_id: int, api=None) -> tuple[dict | None, str | None]:
    """(record, error) of one run: (None, None) when the run uploaded no record"""
    arts = list_artifacts(repo, run_id, api)
    mine = [a for a in arts if a.get("name") == RECORD_ARTIFACT]
    if len(mine) > 1:
        return None, f"it has {len(mine)} artifacts named {RECORD_ARTIFACT}: which one is its record is not known"
    if not mine:
        return None, None
    if mine[0].get("expired"):
        return None, "its record artifact has expired"
    try:
        z = gh_api([f"repos/{repo}/actions/artifacts/{mine[0]['id']}/zip"])
    except RuntimeError as e:
        return None, f"its record artifact could not be downloaded ({e})"
    try:
        with zipfile.ZipFile(io.BytesIO(z)) as zf:
            rec = json.loads(zf.read(RECORD_FILE).decode("utf-8"))
    except (zipfile.BadZipFile, KeyError, ValueError) as e:
        return None, f"its record artifact is not readable ({e})"
    if not isinstance(rec, dict) or rec.get("v") != 1 or rec.get("kind") not in ("nightly", "weekly", "pr", "aside"):
        return None, "its record is not a version 1 record"
    return rec, None


def list_runs(repo: str, since: str, workflow: str, api=None) -> list[dict]:
    """every schedule / dispatch run of the workflow created after `since`: each event is listed on its own (the
    pull request runs do not take places on a page) and every page is followed; more than MAX_PAGES pages is an
    error (the window would not be covered)"""
    api = api or gh_json
    out = []
    for event in EVENTS:
        for page in range(1, MAX_PAGES + 2):
            if page > MAX_PAGES:
                raise RuntimeError(f"more than {MAX_PAGES * 100} {event} runs of {workflow} since {since}: the "
                                   "window is not covered")
            got = api([f"repos/{repo}/actions/workflows/{workflow}/runs?per_page=100&page={page}&event={event}"
                       f"&created=%3E{since}"]).get("workflow_runs", [])
            out += got
            if len(got) < 100:
                break
    return out


def fetch(repo: str, self_id: int, now: datetime, workflow: str = "quality-deep.yml") -> list[dict]:
    since = (now - timedelta(days=WINDOW_DAYS)).strftime("%Y-%m-%dT%H:%M:%SZ")
    runs = []
    for r in list_runs(repo, since, workflow):
        if r["id"] == self_id:
            continue
        jobs, page = [], 1
        while True:
            got = gh_json([f"repos/{repo}/actions/runs/{r['id']}/jobs?per_page=100&page={page}"]).get("jobs", [])
            jobs += [{"name": j["name"], "conclusion": j.get("conclusion"),
                      "steps": [{"name": s["name"], "conclusion": s.get("conclusion")} for s in j.get("steps", [])]}
                     for j in got]
            if len(got) < 100:
                break
            page += 1
        rec, err = read_record(repo, r["id"])
        runs.append({"id": r["id"], "event": r["event"], "head_sha": r["head_sha"], "created_at": r["created_at"],
                     "conclusion": r.get("conclusion"), "jobs": jobs, "record": rec, "record_error": err})
    return runs


# --- command line ----------------------------------------------------------------------------------------------

def write_out(args, rec: dict, entries: list[dict]) -> None:
    if len(entries) > MATRIX_MAX:   # (no plan above makes one; a matrix over the limit starts no job and no error)
        raise ValueError(f"the plan has {len(entries)} matrix entries, more than the {MATRIX_MAX} a matrix holds: not written")
    Path(args.out_record).write_text(json.dumps(rec, indent=1) + "\n", encoding="utf-8")
    Path(args.out_matrix).write_text(json.dumps({"include": entries}) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fetch")
    f.add_argument("--repo", required=True)
    f.add_argument("--self", dest="self_id", type=int, required=True)
    f.add_argument("--out", required=True)
    b = sub.add_parser("base")
    b.add_argument("--runs", required=True)
    b.add_argument("--start", default=str(START_FILE), help="the committed starting point a debt row begins at")
    an = sub.add_parser("anchor", help="the last trusted head: where a range set aside may start (or before it)")
    an.add_argument("--runs", required=True)
    an.add_argument("--start", default=str(START_FILE), help="the committed starting point, read when the window gives none")
    for x in (b, an):
        x.add_argument("--debt", default=str(DEBT_FILE), help="the debt table: a base inside its row moves to the row's head")
    g = sub.add_parser("gaps", help="the scheduled runs since tonight's base that left no record")
    g.add_argument("--runs", required=True)
    p = sub.add_parser("plan")
    p.add_argument("--mode", choices=tuple(BASE_FROM), required=True)
    p.add_argument("--base-from", choices=sorted({f for fs in BASE_FROM.values() for f in fs}), required=True,
                   help="where the base came from: a nightly plan takes one a record gave and no other")
    p.add_argument("--base-run", type=int, help="the run whose record gave the base (the second line of `base`)")
    p.add_argument("--base", required=True)
    p.add_argument("--head", required=True)
    p.add_argument("--base-reason", default="")
    p.add_argument("--remainder-head", help="a nightly plan of a piece: the head of the night's whole range")
    p.add_argument("--now", required=True)
    w = sub.add_parser("weekly")
    w.add_argument("--head", required=True)
    w.add_argument("--now", required=True)
    for x in (p, w):
        x.add_argument("--count", action="append", default=[], metavar="AXIS=N")
        x.add_argument("--per", action="append", default=[], metavar="AXIS=N",
                       help="the shard size of an axis (the `per` subcommand's output); needed for an axis with mutants")
        x.add_argument("--runs", required=True)
        x.add_argument("--out-record", required=True)
        x.add_argument("--out-matrix", required=True)
    m = sub.add_parser("per")
    m.add_argument("--out", required=True, help="a cargo-mutants output directory holding the baseline")
    c = sub.add_parser("core-jobs", help="the number of core shard jobs of a record (0 for a night's)")
    c.add_argument("--record", required=True)
    a = sub.add_parser("age")
    a.add_argument("--record", required=True)
    a.add_argument("--now", required=True)
    a.add_argument("--debt", default=str(DEBT_FILE), help="the debt table (scripts/mutants-age-debt.txt)")
    a.add_argument("--start", default=str(START_FILE), help="the committed starting point a debt row begins at")
    st = sub.add_parser("stopped", help="the record of a run whose plan step ended without one (failed or cancelled)")
    st.add_argument("--mode-file", required=True, help="where the plan step wrote its mode (absent: it stopped before)")
    for name in ("--event", "--schedule", "--set-aside", "--diff-base"):
        st.add_argument(name, default="")
    st.add_argument("--head", required=True)
    st.add_argument("--outcome", required=True)
    st.add_argument("--now", required=True)
    st.add_argument("--out-record", required=True)
    sp = sub.add_parser("split", help="the furthest commit a night's oversize range can be cut at (one matrix holds the piece)")
    sp.add_argument("--base", required=True)
    sp.add_argument("--head", required=True)
    sp.add_argument("--count", action="append", default=[], metavar="AXIS=N", help="tonight's counts (read for the axes only)")
    sp.add_argument("--per", action="append", default=[], metavar="AXIS=N", help="tonight's shard size of each axis")
    sp.add_argument("--probe", required=True, help="a command; with <base> <commit> appended it prints AXIS=N for each axis")
    se = sub.add_parser("select", help="the features, test targets and skips of a diff's test run, from the plan script in --tools")
    se.add_argument("--tools", required=True, help="the directory of the run's scripts")
    se.add_argument("--root", required=True, help="the tree the diff is of")
    se.add_argument("--range", required=True, help="the range, for the error's words")
    se.add_argument("--diff", required=True)
    se.add_argument("--features", default="")
    se.add_argument("--out", required=True, help="where the plan script writes the planned diff")
    se.add_argument("--summary")
    se.add_argument("--env-out", required=True, help="written as features= tests= skips= for the step to read; not written on an error")
    args = ap.parse_args(argv)
    try:
        if args.cmd == "select":
            got = select(Path(args.tools), Path(args.root), Path(args.diff), args.features, Path(args.out), args.range, args.summary)
            Path(args.env_out).write_text("".join(f"{k}={shlex.quote(got[k])}\n" for k in ("features", "tests", "skips")), encoding="utf-8")
            print(f"plan: {got['plan']}")
            return 0
        if args.cmd == "stopped":
            out = Path(args.out_record)
            if out.exists():
                raise ValueError(f"{out} is there: the plan wrote its record, it is not replaced")
            said = Path(args.mode_file)
            mode = (said.read_text(encoding="utf-8").strip() if said.is_file()
                    else mode_of(args.event, args.schedule, args.set_aside, args.diff_base))
            rec = stopped_record(mode, args.head, args.outcome, args.now)
            out.write_text(json.dumps(rec, indent=1) + "\n", encoding="utf-8")
            print(f"{mode}: {STOPPED} (the plan step ended {args.outcome} without a record): nothing tested, no base moved")
            return 0
        if args.cmd == "split":
            per = {k: int(v) for k, v in (c.split("=", 1) for c in args.per)}
            out = subprocess.run(["git", "rev-list", "--first-parent", "--reverse", f"{args.base}..{args.head}"],
                                 capture_output=True, text=True, check=False)
            if out.returncode != 0:
                raise RecordError(f"git rev-list {args.base[:12]}..{args.head[:12]}: {out.stderr.strip()}")
            commits = out.stdout.split()   # (none or one: split_point says it cannot be cut)

            def probe(commit: str) -> dict[str, int]:
                got = subprocess.run([*shlex.split(args.probe), args.base, commit], capture_output=True, text=True, check=False)
                if got.returncode != 0:
                    raise RuntimeError(f"the probe of {commit[:12]} failed (exit {got.returncode}): {got.stderr.strip()[-300:]}")
                counts = dict(kv.split("=", 1) for kv in got.stdout.split())
                if set(counts) != set(AXES):
                    raise RuntimeError(f"the probe of {commit[:12]} named {sorted(counts)}, not {sorted(AXES)}")
                return {k: int(v) for k, v in counts.items()}
            mid, counts, said = split_point(commits, probe, per)
            for line in said:
                print(f"probed {line}", file=sys.stderr)
            if mid is None:
                print(f"error: {range_id(args.base, args.head)} cannot be cut at a commit: the first of its {len(commits)} "
                      f"commit(s) alone takes more than the {MATRIX_MAX} a matrix holds", file=sys.stderr)
                return ERROR
            print(mid)
            print(f"cut {range_id(args.base, args.head)} at {mid[:12]}: {range_id(args.base, mid)} {counts} "
                  f"({jobs_of(counts, per)} jobs at tonight's shard sizes) is tonight's, {range_id(mid, args.head)} the next night's",
                  file=sys.stderr)
            return 0
        if args.cmd == "fetch":
            runs = fetch(args.repo, args.self_id, datetime.now(timezone.utc))
            Path(args.out).write_text(json.dumps(runs), encoding="utf-8")
            print(f"read {len(runs)} run(s), {sum(1 for r in runs if r['record'])} with a record")
            return 0
        if args.cmd == "per":
            build_s, test_s = read_baseline(Path(args.out))
            print(per_from_baseline(build_s, test_s))
            print(f"unmutated baseline {build_s:.0f} s build + {test_s:.0f} s test", file=sys.stderr)
            return 0
        if args.cmd == "core-jobs":
            rec = json.loads(Path(args.record).read_text(encoding="utf-8"))
            if rec.get("kind") == "weekly":
                print(int(rec["core"]["jobs"]))
            elif rec.get("kind") in ("nightly", "pr", "aside"):
                print(0)
            else:
                raise ValueError(f"{args.record}: not a record (kind {rec.get('kind')!r})")
            return 0
        if args.cmd == "age":
            rec = json.loads(Path(args.record).read_text(encoding="utf-8"))
            began = read_start(Path(args.start))
            if began is None:
                raise RecordError(f"{Path(args.start).name} is not there: a debt row is checked against the starting point")
            errors, line = age(rec.get("open", []), args.now, read_debt(Path(args.debt), began[0]))
            for e in errors:
                print(f"error: {e}", file=sys.stderr)
            print(line)
            return 1 if errors else 0
        runs = json.loads(Path(args.runs).read_text(encoding="utf-8"))
        if args.cmd in ("base", "anchor"):
            began = read_start(Path(args.start))
            rows = read_debt(Path(args.debt), began[0]) if began else []
        if args.cmd == "base":
            sha, why, run = pick(runs)
            if sha:
                sha, moved = debt_floor(sha, rows)
                why = f"{why}; {moved}" if moved else why
            print(sha or "")
            if sha:
                print(run)
            print(why if sha else f"error: {why}", file=sys.stderr)
            return 0 if sha else NO_BASE
        if args.cmd == "anchor":
            sha, why = anchor(runs, Path(args.start))
            if sha:
                sha, moved = debt_floor(sha, rows)
                why = f"{why}; {moved}" if moved else why
            print(sha or "")
            print(why if sha else f"error: {why}", file=sys.stderr)
            return 0 if sha else NO_BASE
        if args.cmd == "gaps":
            found, line = gaps(runs)
            for one in found:
                print(f"error: {gap_line(one)}", file=sys.stderr)
            print(line)
            return GAP if found else 0
        counts = {k: int(v) for k, v in (c.split("=", 1) for c in args.count)}
        per = {k: int(v) for k, v in (c.split("=", 1) for c in args.per)}
        if args.cmd == "weekly":
            rec, entries = weekly_record(args.head, open_ranges(runs), args.now, counts, per)
            write_out(args, rec, entries)
            core = rec["core"]
            print(f"weekly: {rec['state']}, core mutants {core['counts']}, per shard {core['per']}, core shards "
                  f"{core['shards']}, {len(entries)} job(s), {len(rec['taken'])} open range(s) taken, "
                  f"{len(rec['stale'])} older than {MAX_AGE_DAYS} days")
            for d in rec["deferred"]:
                print(f"deferred: range {range_id(d['base'], d['head'])} ({d['jobs']} jobs) does not fit this week's matrix "
                      f"of {MATRIX_MAX} entries with what is taken before it: it stays open for a later weekly run")
            said = []
            if rec["state"] == "over-cap":
                said.append(f"the core plan takes {max(core['shards'].values())} shards on an axis, over the cap of "
                            f"{core['cap']} ({WEEKLY_PARALLEL} jobs at a time for {WEEKLY_BUDGET_H} h, "
                            f"{len(core['axes'])} axis/axes this run): no core shard is run this week")
            for o in rec["oversize"]:
                said.append(f"open range {range_id(o['base'], o['head'])} takes {o['jobs']} jobs, more than the "
                            f"{MATRIX_MAX} a matrix holds: no weekly run can take it, it has to be recorded again in pieces")
            if said:   # (the plan is written: what it holds runs, and the plan step ends red with these lines)
                print("error: " + "; ".join(said), file=sys.stderr)
                return OVER_CAP
            return 0
        rec, entries = nightly_record(args.mode, args.base, args.head, counts,
                                      open_ranges(runs) if args.mode in CARRYING else [], args.base_reason, per,
                                      base_from=args.base_from, base_run=args.base_run, remainder=args.remainder_head)
        if (args.mode, rec["state"]) in (("nightly", "over-cap"), ("aside", "set-aside")):
            rec["open"] = rec["open"] + [{"base": args.base, "head": args.head, "counts": counts,
                                          "per": rec["per"], "since": args.now}]
        write_out(args, rec, entries)
        print(f"{args.mode}: {rec['state']}, {range_id(args.base, args.head)}, mutants {counts}, "
              f"per shard {rec['per']}, shards {rec['shards']}"
              + (": not run here, set aside for the weekly run" if rec["state"] == "set-aside" else ""))
        if rec.get("remainder"):
            print(f"piece: {range_id(args.base, args.head)} is the part of {range_id(args.base, args.remainder_head)} one "
                  f"matrix holds; {range_id(args.head, args.remainder_head)} is the next night's diff")
        if rec["state"] == "oversize":
            jobs = sum(rec["shards"].values())
            print(f"error: {range_id(args.base, args.head)} takes {jobs} jobs ({rec['shards']}), over the cap of a night "
                  f"and more than the {MATRIX_MAX} a matrix holds: it is not set aside as one range. Record it in "
                  "pieces (dispatches with diff_base, diff_head and set_aside), oldest first", file=sys.stderr)
            return ERROR
        if rec["state"] == "over-cap":
            print(f"error: the plan of {range_id(args.base, args.head)} takes {max(rec['shards'].values())} shards on "
                  f"an axis, over the cap of {CAP} ({' / '.join(f'{a} {CAP * n}' for a, n in rec['per'].items())} mutants): not run tonight"
                  + (", set aside for the weekly run" if args.mode == "nightly" else ""), file=sys.stderr)
            return OVER_CAP
        return 0
    except (RecordError, ValueError, KeyError, OSError, RuntimeError) as e:
        print(f"error: {e}", file=sys.stderr)
        return ERROR


if __name__ == "__main__":
    sys.exit(main())
