#!/usr/bin/env python3
"""The workflows' cheap steps, run here before a series goes to ci/**, and the receipt of that run.

A landing's cheap prepass does not build, so a red clippy line, a broken doc link or a stale
review table used to be found by the CI only, a full round later. This script reads every
`run:` step of every workflow (.github/workflows/*.yml) and sorts each one by the first rule
of scripts/local-receipt-rules.tsv that matches its command:

    local   the step is run here, with the env and working directory the workflow gives it
    ci      the step is the CI's (a test leg, a toolchain install, a step that reads the event);
            the rule says why

A step no rule matches is an error, so a step added to a workflow is run here from that day or
is written down as the CI's. A rule that matches no step is an error too.

    local_receipt.py steps     print every step with its class and rule
    local_receipt.py run       run the local steps on HEAD (a clean checkout), write the receipt
    local_receipt.py check     exit 0 only with a receipt of HEAD's code: every local step run, all green

    local_receipt.py run --slow   the slow steps (the lib coverage and its ratchet), a second receipt
                                  that `check` asks for when the series changes one of their inputs

The receipt is keyed by the blob list of HEAD without the ledgers a landing writes itself: a
change of any other file, a workflow or the rules among them, asks for a new run, and a file
the checkout has and HEAD does not stops the run. No step, or nothing read, is an error, not a pass.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
import tomllib
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ledgers import SEMI_GENERATED, blank_integration  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
WORKFLOWS = ".github/workflows"
RULES = "scripts/local-receipt-rules.tsv"
RUN = re.compile(r"^(\s*)(- )?run:\s*(.*)$")
PAIR = re.compile(r"^\s*([A-Za-z_][A-Za-z0-9_-]*):\s*(.*?)\s*$")
# what a landing writes itself after the rebase (land.py's LOCAL_LEDGERS and the API snapshot; a
# test holds the two lists equal): a receipt outlives a change of these and of nothing else
LANDING_WRITES = frozenset(("docs/integration-status.md", "docs/integration-levels.md", "docs/oracle-status.md",
                            "docs/wiring-status.md", "docs/coverage/status.md", "docs/PUBLIC_API_SNAPSHOT.txt"))
CLASSES = ("local", "slow", "ci")
# a series that changes one of these needs the `slow` steps too (the lib coverage ratchet): the
# lib's sources, the files they include with #[path] (read from the sources), the manifests and
# build scripts, the ratchet and its baseline, and the workflows that hold a slow step
SLOW_PATHS = ("src/",)
SLOW_NAMES = ("Cargo.toml", "Cargo.lock", "build.rs")
SLOW_FILES = ("scripts/line_coverage_ratchet.py", "scripts/line-coverage-baseline.txt")
INCLUDE = re.compile(r'^\s*#\[path\s*=\s*"([^"]+)"\]', re.M)
BASE = "origin/main"
# what the runner gives a step and this machine does not: a local step may not read it
RUNNER_ONLY = re.compile(r"\$\{\{|\$\{?GITHUB_|\$\{?RUNNER_")


class ReceiptError(Exception):
    pass


def indent(line: str) -> int:
    return len(line) - len(line.lstrip(" "))


def live(line: str) -> bool:
    return bool(line.strip()) and not line.lstrip().startswith("#")


def block(lines: list[str], start: int, depth: int) -> list[str]:
    """the lines after `start` that are deeper than `depth` (blank lines kept)"""
    out = []
    for line in lines[start + 1:]:
        if line.strip() and indent(line) <= depth:
            break
        out.append(line)
    return out


def unquote(value: str) -> str:
    return value[1:-1] if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'" else value


def env_at(lines: list[str], first: int, last: int, depth: int) -> dict[str, str]:
    """the pairs of every `env:` key at `depth` between two lines"""
    env: dict[str, str] = {}
    for k in range(first, last):
        if lines[k].strip() == "env:" and indent(lines[k]) == depth:
            for pair in block(lines, k, depth):
                m = PAIR.match(pair)
                if m and live(pair) and indent(pair) > depth:
                    env[m.group(1)] = unquote(m.group(2))
    return env


def steps(text: str, name: str) -> list[dict]:
    """every `run:` step of one workflow, in file order: its command (all lines), the env of
    the workflow, the job and the step (the later wins), its shell and working directory"""
    lines = text.splitlines()
    found: list[dict] = []
    for k, line in enumerate(lines):
        m = RUN.match(line)
        if not m or line.lstrip().startswith("#"):
            continue
        item = indent(line) if m.group(2) else None
        depth = indent(line) + (2 if m.group(2) else 0)   # where the step's keys are
        rest = m.group(3).strip()
        if rest[:1] in ("|", ">"):
            if rest not in ("|", "|-", "|+", ">", ">-", ">+"):
                raise ReceiptError(f"{name}:{k + 1}: a block scalar header this script does not read: {rest!r}")
            body = block(lines, k, depth)
            cut = min((indent(b) for b in body if b.strip()), default=0)
            if rest[0] == "|":   # the script as bash gets it: the block's own indent removed, nothing else
                cmd = "\n".join(b[cut:] for b in body).strip("\n")
            else:
                cmd = " ".join(b.strip() for b in body if b.strip())
        else:
            cmd = unquote(rest)
        if not cmd:
            raise ReceiptError(f"{name}:{k + 1}: a `run:` with no command")
        # the step: from its `- ` line to the next line at or above that indent
        first = k
        if item is None:
            while first > 0 and not (lines[first].lstrip().startswith("- ") and indent(lines[first]) == depth - 2):
                first -= 1
            item = depth - 2
        last = first + 1
        while last < len(lines) and not (live(lines[last]) and indent(lines[last]) <= item):
            last += 1
        # the job: the key two levels above the steps list
        job = first
        while job > 0 and not (live(lines[job]) and indent(lines[job]) < item - 2):
            job -= 1
        job_end = job + 1
        while job_end < len(lines) and not (live(lines[job_end]) and indent(lines[job_end]) <= indent(lines[job])):
            job_end += 1
        env = {**env_at(lines, 0, len(lines), 0), **env_at(lines, job, job_end, indent(lines[job]) + 2),
               **env_at(lines, first, last, depth)}
        attrs = {}
        for row in lines[first:last]:
            key = row.lstrip()
            p = PAIR.match(key[2:] if key.startswith("- ") else key)
            if p and live(row) and indent(row) + (2 if key.startswith("- ") else 0) == depth:
                attrs[p.group(1)] = unquote(p.group(2))
        found.append({"workflow": name, "line": k + 1, "cmd": cmd, "env": env,
                      "shell": attrs.get("shell", "bash"), "cwd": attrs.get("working-directory", ""),
                      "job": lines[job].strip().rstrip(":"), "if": attrs.get("if", "")})
    return found


def workflow_steps(root: Path) -> list[dict]:
    files = sorted((root / WORKFLOWS).glob("*.yml"))
    found: list[dict] = []
    for f in files:
        found += steps(f.read_text(encoding="utf-8"), f.name)
    if not found:
        raise ReceiptError(f"no `run:` step read from {len(files)} workflow file(s) of {root}: "
                           "nothing to sort is an error, not a pass")
    return found


def read_rules(text: str) -> list[dict]:
    rules = []
    for n, row in enumerate(text.splitlines(), 1):
        if not row.strip() or row.startswith("#"):
            continue
        cols = row.split("\t")
        if len(cols) != 3 or cols[0] not in CLASSES or len(cols[2].strip()) < 12:
            raise ReceiptError(f"{RULES}:{n}: a rule is `local|slow|ci<TAB>regex<TAB>reason (12 characters or more)`")
        try:
            rules.append({"class": cols[0], "re": re.compile(cols[1], re.M), "src": cols[1], "reason": cols[2], "n": n})
        except re.error as e:
            raise ReceiptError(f"{RULES}:{n}: {e}") from e
    if not rules:
        raise ReceiptError(f"{RULES}: no rule")
    return rules


def rule_text(step: dict) -> str:
    """what a rule's regex is searched in: the command, then one `env: KEY=value` line per pair"""
    return "\n".join([step["cmd"], *(f"env: {k}={v}" for k, v in sorted(step["env"].items()))])


def sort_steps(found: list[dict], rules: list[dict]) -> list[dict]:
    """each step with the first rule that matches it; errors for a step without a rule, a rule
    without a step, and a local step that reads what only the runner has"""
    used: set[int] = set()
    problems: list[str] = []
    out = []
    for s in found:
        rule = next((r for r in rules if r["re"].search(rule_text(s))), None)
        where = f"{s['workflow']}:{s['line']}"
        if rule is None:
            problems.append(f"{where}: no rule for this step (run it here: a `local` rule; the CI's: a `ci` rule "
                            f"with the reason): {s['cmd'].splitlines()[0][:100]}")
            continue
        used.add(rule["n"])
        if rule["class"] != "ci":
            reads = [v for v in (s["cmd"], s["cwd"], *s["env"].values()) if RUNNER_ONLY.search(v)]
            if reads or s["shell"] != "bash":
                problems.append(f"{where}: a `{rule['class']}` rule (line {rule['n']}) matches a step that reads the runner "
                                f"({(reads or [s['shell']])[0][:60]!r}): {s['cmd'].splitlines()[0][:80]}")
                continue
        out.append({**s, "class": rule["class"], "rule": rule["n"]})
    problems += [f"{RULES}:{r['n']}: the rule matches no step (stale): {r['src']}" for r in rules if r["n"] not in used]
    if problems:
        raise ReceiptError(f"{len(problems)} problem(s) sorting {len(found)} steps:\n  " + "\n  ".join(problems))
    return out


def local_steps(root: Path, cls: str = "local") -> list[dict]:
    """the steps of one class to run here, in the workflows' order, each command once (the
    first workflow that has it names it)"""
    rules = read_rules((root / RULES).read_text(encoding="utf-8"))
    seen: set[str] = set()
    out = []
    for s in sort_steps(workflow_steps(root), rules):
        unit = {"cmd": s["cmd"], "env": s["env"], "cwd": s["cwd"]}
        key = json.dumps(unit, sort_keys=True)
        if s["class"] == cls and key not in seen:
            seen.add(key)
            out.append(unit)
    if not out:
        raise ReceiptError(f"no {cls} step: nothing to run is an error, not a pass")
    return out


def git(root: Path, *args: str) -> str:
    r = subprocess.run(["git", *args], cwd=root, capture_output=True, text=True)
    if r.returncode != 0:
        raise ReceiptError(f"git {' '.join(args)}: {r.stderr.strip()[-200:]}")
    return r.stdout


def compiled(path: str) -> bool:
    return path not in LANDING_WRITES


def code_key(root: Path) -> str:
    """the blobs of HEAD but the ledgers a landing writes and the generated column of
    docs/MODULES.md (the workflows and the rules among them): what a receipt is a receipt of"""
    listed = []
    for row in git(root, "ls-tree", "-r", "HEAD").splitlines():
        path = row.split("\t", 1)[1]
        if not compiled(path):
            continue
        if path in SEMI_GENERATED:
            # the landing rewrites this file's generated column: the row stands for the rest of it
            rest = blank_integration(git(root, "show", f"HEAD:{path}"))
            row = f"{row.split()[0]} rest {hashlib.sha256(rest.encode()).hexdigest()}\t{path}"
        listed.append(row)
    if not listed:
        raise ReceiptError("HEAD lists no file")
    return hashlib.sha256("\n".join(listed).encode()).hexdigest()


def receipt_dir() -> Path:
    """where the receipts are kept: a state directory, not a cache one (a receipt is the evidence a landing
    asks for, and what clears a cache directory would take it: on 2026-11-24 a receipt of 85 minutes left
    with a cache sweep and the landing asked for the run again)"""
    base = os.environ.get("LOCAL_RECEIPT_DIR")
    return Path(base) if base else Path.home() / ".local" / "state" / "alice" / "local-receipts"


def old_receipt_dir() -> Path:
    """where they were kept until 2026-11-25"""
    return Path.home() / ".cache" / "alice-siblings" / "local-receipts"


def adopt_old(path: Path) -> bool:
    """a receipt that is still in the old place only is copied to the new one, once, with a line on stderr
    (the old file is left as it is); False when there is none or the directory was given by the environment"""
    if os.environ.get("LOCAL_RECEIPT_DIR") or path.exists():
        return False
    old = old_receipt_dir() / path.name
    if not old.is_file():
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(old, path)
    print(f"local_receipt: warning: {path.name} was read from the old place {old.parent} (a cache directory) and "
          f"copied to {path.parent}; receipts are written and read there from now on", file=sys.stderr)
    return True


def receipt_path(key: str, cls: str = "local") -> Path:
    return receipt_dir() / (f"{key}.json" if cls == "local" else f"{key}.{cls}.json")


def included(root: Path) -> set[str]:
    """the files outside src/ that the lib compiles: what a file of HEAD's src/ includes with
    #[path = "..."], and what an included file includes, to the end (each path is relative to
    the directory of the file that names it); an include that names no file of HEAD is an error"""
    tracked = set(git(root, "ls-files").splitlines())
    todo = sorted(t for t in tracked if t.startswith("src/") and t.endswith(".rs"))
    read: set[str] = set(todo)
    out: set[str] = set()
    while todo:
        f = todo.pop()
        for rel in INCLUDE.findall((root / f).read_text(encoding="utf-8")):
            target = os.path.normpath(os.path.join(os.path.dirname(f), rel)).replace(os.sep, "/")
            if target not in tracked:
                raise ReceiptError(f"{f}: #[path = \"{rel}\"] names {target}, not a file of this checkout")
            if not target.startswith("src/"):
                out.add(target)
            if target not in read:
                read.add(target)
                todo.append(target)
    return out


def slow_inputs(root: Path) -> tuple[set[str], set[str]]:
    """(the #[path] includes, the workflows that hold a slow step)"""
    rules = read_rules((root / RULES).read_text(encoding="utf-8"))
    holders = {f"{WORKFLOWS}/{s['workflow']}" for s in sort_steps(workflow_steps(root), rules) if s["class"] == "slow"}
    return included(root), holders


def needs_slow(root: Path, base: str | None = None) -> list[str]:
    """the inputs of the slow steps that HEAD changes since it left `base` (a base that cannot
    be read is an error: the answer is not "nothing changed")"""
    fork = git(root, "merge-base", base or BASE, "HEAD").strip()
    changed = git(root, "diff", "--name-only", fork, "HEAD").splitlines()
    includes, holders = slow_inputs(root)
    return [f for f in changed if f.startswith(SLOW_PATHS) or f.rsplit("/", 1)[-1] in SLOW_NAMES
            or f in SLOW_FILES or f in includes or f in holders]


def shell(root: Path, logs: Path):
    """a step as the runner's bash runs it (`-e -o pipefail`), its output in logs/NNN.log; the
    workflows call `python`, which a machine with only `python3` does not have: then `python`
    is this interpreter, through a directory put first on PATH"""
    path = os.environ.get("PATH", "")
    if shutil.which("python") is None:
        shim = logs / "bin"
        shim.mkdir(exist_ok=True)
        if not (shim / "python").exists():
            (shim / "python").symlink_to(sys.executable)
        path = f"{shim}{os.pathsep}{path}"

    def runner(n: int, unit: dict) -> int:
        with open(logs / f"{n:03d}.log", "w", encoding="utf-8") as log:
            return subprocess.run(["bash", "-e", "-o", "pipefail", "-c", unit["cmd"]], cwd=root / unit["cwd"],
                                  env={**os.environ, "PATH": path, **unit["env"]}, stdout=log,
                                  stderr=subprocess.STDOUT).returncode
    return runner


def run(root: Path, runner=None, only: str | None = None, cls: str = "local") -> tuple[Path | None, list[dict]]:
    """run every step of the class to the end (a red step does not stop the next) and write
    the receipt; with `only` (a regex) run the matching steps and write nothing"""
    # an untracked file counts: a build reads it (a new module, test or example) and HEAD does not have it
    dirty = [row for row in git(root, "status", "--porcelain", "--untracked-files=all").splitlines()
             if compiled(row[3:])]
    if dirty and only is None:
        raise ReceiptError(f"{len(dirty)} file(s) differ from HEAD or are not in it ({dirty[0][3:]} ...): "
                           "the receipt is of a commit, commit (or remove) first")
    units = local_steps(root, cls)
    key = code_key(root)
    logs = receipt_dir() / (f"{key}.logs" if cls == "local" else f"{key}.{cls}.logs")
    if runner is None:
        logs.mkdir(parents=True, exist_ok=True)
        runner = shell(root, logs)
    ran = []
    for n, unit in enumerate(units, 1):
        if only is not None and not re.search(only, unit["cmd"]):
            continue
        t0 = time.monotonic()
        rc = runner(n, unit)
        print(f"local_receipt: {cls} {n}/{len(units)} rc={rc} {time.monotonic() - t0:.0f}s :: "
              f"{unit['cmd'].splitlines()[0][:110]}", flush=True)
        ran.append({**unit, "rc": rc})
    if only is not None:
        return None, ran
    path = receipt_path(key, cls)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"key": key, "head": git(root, "rev-parse", "HEAD").strip(), "steps": ran,
                                "compared": len(ran)}, indent=1) + "\n", encoding="utf-8")
    return path, ran


def check_class(root: Path, cls: str) -> str:
    units = local_steps(root, cls)
    key = code_key(root)
    path = receipt_path(key, cls)
    flag = "" if cls == "local" else f" --{cls}"
    adopt_old(path)
    if not path.exists():
        raise ReceiptError(f"no {'' if cls == 'local' else cls + ' '}receipt for the code of HEAD ({key[:12]}): run `python3 scripts/local_receipt.py "
                           f"run{flag}` on this commit (the workflows' {len(units)} {cls} steps) before the landing")
    data = json.loads(path.read_text(encoding="utf-8"))
    ran = data.get("steps") or []
    if data.get("key") != key or [{k: r.get(k) for k in ("cmd", "env", "cwd")} for r in ran] != units:
        raise ReceiptError(f"the receipt {path.name} is not of these {len(units)} steps: run it again")
    red = [r["cmd"].splitlines()[0] for r in ran if r.get("rc") != 0]
    if red:
        raise ReceiptError(f"{len(red)} of {len(ran)} {cls} step(s) not green in the receipt: {red[0]}")
    return f"{cls} receipt: {len(ran)} of {len(units)} steps green on the code of HEAD ({key[:12]})"


def check(root: Path, base: str | None = None) -> str:
    """the line land.py prints, or ReceiptError: no receipt, another set of steps, a red step,
    nothing run; the `slow` receipt too when the series changes an input of the slow steps (needs_slow).
    When both are asked and both are missing, the one error names both (each is a run of its own)"""
    touched = needs_slow(root, base)
    lines, missing = [], []
    for cls in ("local", "slow") if touched else ("local",):   # (both are asked before either is reported)
        try:
            lines.append(check_class(root, cls))
        except ReceiptError as e:
            missing.append(str(e))
    if len(missing) == 1:
        raise ReceiptError(missing[0])
    if missing:
        raise ReceiptError(f"{len(missing)} receipts are missing or not green:\n" + "\n".join(f"  - {m}" for m in missing))
    if not touched:
        return f"{lines[0]}; slow receipt not asked (no input of the lib coverage changed since {base or BASE})"
    return f"{lines[0]}; {lines[1]} ({len(touched)} input(s) of the lib coverage changed: {touched[0]} ...)"


# ── cover: the CI job that runs each local / slow step on a landing SHA (the public lane's check) ──
EVIDENCE = ".github/ci-evidence.toml"
CI_PUSH = ("push", "refs/heads/ci/x")   # the event and ref of a ci/<id> push, as a landing makes it
PATH_TOKEN = re.compile(r"(?<![\w$./-])((?:scripts|src|tests|docs|benches|examples|python|web|fuzz|crates|\.github)/[\w./+-]*)")
DECIDE = re.compile(r"changed_paths\.py\s+decide\b[\s\S]*?--patterns-file\s+(\S+)")
NEEDS = re.compile(r"\bneeds\.([\w-]+)\.outputs\.([\w-]+)")
FALLBACK = re.compile(r"^\$\{\{\s*steps\.([\w-]+)\.outputs\.[\w-]+\s*\|\|\s*'(true|false)'\s*\}\}$")
NOT_READ = ("after-landing", "main-after-landing", "weekly")   # legs a landing does not wait for


def _bare(expr) -> str:
    s = str(expr).strip()
    return s[3:-2].strip() if s.startswith("${{") and s.endswith("}}") else s


def same_command(a: str, b: str) -> bool:
    """two commands are one when they differ only in the interpreter name `python` / `python3` at
    the start of a line (the rules read them as one: `^python3? scripts/...`)"""
    norm = lambda s: re.sub(r"(?m)^python3? ", "python ", s)  # noqa: E731
    return norm(a) == norm(b)


def step_inputs(step: dict) -> list[str]:
    """the repository paths a step's command names (a directory as itself, ending in /)"""
    return sorted({m.group(1).rstrip(".") for m in PATH_TOKEN.finditer(step["cmd"])})


def _selected(path: str, rules) -> bool:
    import changed_paths as cp  # noqa: PLC0415
    probe = path + "x.rs" if path.endswith("/") else path
    return cp.selected(probe, rules)


class Workflow:
    """one workflow as a ci/<id> push sees it: its parsed jobs, the outputs its gate jobs give"""

    def __init__(self, root: Path, name: str):
        import changed_paths as cp  # noqa: PLC0415
        self.name, self.root = name, root
        self.data = cp.load_yaml((root / WORKFLOWS / name).read_text(encoding="utf-8"))
        self.jobs = self.data.get("jobs") or {}

    def ctx(self) -> dict:
        import ci_triggers_check as ct  # noqa: PLC0415
        return ct.event_ctx(*CI_PUSH)

    def truth(self, expr, ctx: dict) -> bool:
        import ci_triggers_check as ct  # noqa: PLC0415
        return bool(ct.evaluate(_bare(expr), ctx, ct.FUNCTIONS))

    def output(self, job: str, out: str) -> tuple[str, str | None]:
        """(the value job `job` gives output `out` on a ci/<id> push, the patterns file it is decided by)
        'gated' with the file when a changes job decides it from the change's paths; ReceiptError when
        this cannot be read"""
        j = self.jobs.get(job)
        if not isinstance(j, dict):
            raise ReceiptError(f"{self.name}: needs job `{job}`, which the file does not have")
        for s in j.get("steps") or []:
            m = DECIDE.search(str(s.get("run") or "")) if isinstance(s, dict) else None
            if m:
                return "gated", m.group(1)
        expr = str((j.get("outputs") or {}).get(out, ""))
        m = FALLBACK.match(expr.strip())
        if not m:
            raise ReceiptError(f"{self.name}: output `{job}.{out}` = {expr!r} is not read here (a changes job's "
                               "decide, or `steps.<id>.outputs.<x> || '<literal>'`)")
        sid, literal = m.groups()
        step = next((s for s in j.get("steps") or [] if isinstance(s, dict) and s.get("id") == sid), None)
        if step is None:
            raise ReceiptError(f"{self.name}: output `{job}.{out}` reads step `{sid}`, which job `{job}` does not have")
        if "if" in step and not self.truth(step["if"], self.ctx()):
            return literal, None   # the step does not run on a ci/<id> push: the literal is the output
        raise ReceiptError(f"{self.name}: output `{job}.{out}` is decided at run time on a ci/<id> push (step `{sid}`)")

    def job_gate(self, job: str) -> tuple[bool, str | None]:
        """(the job runs on a ci/<id> push, the patterns file that decides it, or None when every push runs it)"""
        j = self.jobs.get(job)
        if not isinstance(j, dict):
            raise ReceiptError(f"{self.name}: no job `{job}`")
        cond = j.get("if")
        if cond is None:
            return True, None
        ctx, gate = self.ctx(), None
        names = NEEDS.findall(str(cond))
        for nj, out in names:
            value, file = self.output(nj, out)
            if file:
                gate = file
            ctx[f"needs.{nj}.outputs.{out}"] = value
        if gate is None:
            return self.truth(cond, ctx), None
        on = {k: (v if v != "gated" else "true") for k, v in ctx.items()}
        off = {k: (v if v != "gated" else "false") for k, v in ctx.items()}
        if not self.truth(cond, on):
            return False, gate
        return True, (None if self.truth(cond, off) else gate)

    def legs(self, job: str, evidence: dict) -> list[dict]:
        """the matrix legs of `job` on a ci/<id> push a landing waits for (one empty leg without a matrix)"""
        import ci_triggers_check as ct  # noqa: PLC0415
        j = self.jobs[job]
        matrix = (j.get("strategy") or {}).get("matrix") if isinstance(j.get("strategy"), dict) else None
        if matrix is None:
            return [{}]
        if not isinstance(matrix, dict) or "include" in matrix or "exclude" in matrix:
            raise ReceiptError(f"{self.name}: job `{job}`: a matrix this does not read (include / exclude / an expression)")
        axes = {}
        for key, v in matrix.items():
            vals = ct.evaluate(_bare(v), self.ctx()) if isinstance(v, str) else v
            if not isinstance(vals, list) or not vals:
                raise ReceiptError(f"{self.name}: job `{job}`: matrix `{key}` is {vals!r} on a ci/<id> push")
            axes[key] = [str(x) for x in vals]
        unread = {(leg.get("matrix")) for leg in evidence.get("legs", [])
                  if leg.get("workflow") == self.name and leg.get("job") == job and leg.get("class") in NOT_READ}
        out = []
        for combo in __import__("itertools").product(*axes.values()):
            leg = {f"matrix.{k}": v for k, v in zip(axes, combo)}
            if not unread.intersection(combo):
                out.append(leg)
        return out


def cover(root: Path) -> tuple[list[str], list[str]]:
    """(one row per local / slow step, the problems): each step must have a CI counterpart a landing's CI
    receipt holds green on the landing SHA (scripts/land.py drops the local receipt on the public lane on
    this check alone):
      every-push   a job of a landing workflow (.github/ci-evidence.toml) that every ci/<id> push runs,
                   the step's `if:` true on at least one leg the landing waits for;
      path-gated   the same, but the job runs when the change touches the patterns file of its changes
                   job: every path the command names (and, for a slow step, every input of the lib
                   coverage) is selected by that file, so a change that skips the job leaves its inputs as
                   main has them;
      twin         a step of a workflow a landing does not run, whose command a mapped step runs too.
    A step none of these maps, and no step at all, are problems (compared 0 is a failure, not a pass)."""
    import changed_paths as cp  # noqa: PLC0415
    import ci_triggers_check as ct  # noqa: PLC0415
    evidence = tomllib.loads((root / EVIDENCE).read_text(encoding="utf-8"))
    classes = evidence.get("workflows") or {}
    rules = read_rules((root / RULES).read_text(encoding="utf-8"))
    found = [s for s in sort_steps(workflow_steps(root), rules) if s["class"] in ("local", "slow")]
    flows: dict[str, Workflow] = {}
    rows, problems, mapped = [], [], {}
    # the inputs of the lib coverage (needs_slow): src/, the lib's own manifest, lock and build script at the
    # root (a manifest or lock of another crate under the tree does not build the lib), the ratchet and its
    # baseline, every #[path] include, and every workflow that holds a slow step
    includes, holders = slow_inputs(root) if any(s["class"] == "slow" for s in found) else (set(), set())
    slow_probe = [*SLOW_PATHS, *SLOW_NAMES, *SLOW_FILES, *sorted(includes), *sorted(holders)]

    def verdict(s: dict) -> str:
        where = f"{s['workflow']}:{s['line']}"
        if classes.get(s["workflow"]) != "landing":
            raise ReceiptError(f"{where}: workflow class {classes.get(s['workflow'])!r}, not a landing workflow")
        wf = flows.setdefault(s["workflow"], Workflow(root, s["workflow"]))
        push = cp.triggers(wf.data).get("push")
        branches = push.get("branches") if isinstance(push, dict) else None
        if not isinstance(push, dict) or "ci/**" not in cp.name_list(branches or [], "push.branches"):
            raise ReceiptError(f"{where}: {s['workflow']} is not pushed on ci/**")
        if push.get("paths") is not None or push.get("paths-ignore") is not None:
            raise ReceiptError(f"{where}: {s['workflow']} has a push paths filter this does not read")
        runs, gate = wf.job_gate(s["job"])
        if not runs:
            raise ReceiptError(f"{where}: job `{s['job']}` does not run on a ci/<id> push")
        legs = wf.legs(s["job"], evidence)
        on = [leg for leg in legs if not s["if"] or wf.truth(s["if"], {**wf.ctx(), **leg})]
        if not on:
            raise ReceiptError(f"{where}: the step's `if:` holds on none of the {len(legs)} leg(s) a landing waits for")
        leg = ", ".join(v for v in on[0].values()) or "-"
        if gate is None:
            return f"every-push\t{s['job']} ({leg}; {len(on)}/{len(legs)} legs)"
        pats = cp.compile_patterns(cp.read_patterns(str(root / gate), []))
        named = step_inputs(s)
        if s["class"] == "slow":
            named += slow_probe
        if not named:
            raise ReceiptError(f"{where}: path-gated by {gate}, and the command names no input to check against it")
        outside = [p for p in named if not _selected(p, pats)]
        if outside:
            raise ReceiptError(f"{where}: path-gated by {gate}, which does not select {outside} (the step reads "
                               "it, so a change to it would skip the job that runs the step)")
        return f"path-gated\t{s['job']} by {gate} ({len(named)} input(s) selected)"

    deferred = []
    for s in found:
        try:
            v = verdict(s)
            mapped[s["cmd"]] = f"{s['workflow']}:{s['line']}"
            rows.append(f"{s['class']}\t{s['workflow']}:{s['line']}\t{v}")
        except ReceiptError as e:
            deferred.append((s, str(e)))
        except (ct.ExprError, cp.FormError) as e:
            problems.append(f"{s['workflow']}:{s['line']}: {e}")
    for s, why in deferred:
        twin = next((w for cmd, w in mapped.items() if same_command(cmd, s["cmd"])), None)
        if twin and classes.get(s["workflow"]) != "landing":
            rows.append(f"{s['class']}\t{s['workflow']}:{s['line']}\ttwin\t{twin} runs the same command")
        else:
            problems.append(why)
    if not found:
        problems.append("no local or slow step: nothing compared is an error, not a pass")
    return rows, problems


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("what", choices=("steps", "run", "check", "cover"))
    ap.add_argument("--only", help="run: a regex; only the matching steps are run and no receipt is written")
    ap.add_argument("--slow", action="store_true", help="run: the `slow` steps (the lib coverage ratchet, about "
                    "half an hour) in place of the local ones; their receipt is asked when the series changes src/")
    ap.add_argument("--base", default=BASE, help=f"check: the branch the series left (default {BASE})")
    args = ap.parse_args(argv)
    try:
        if args.what == "steps":
            rules = read_rules((ROOT / RULES).read_text(encoding="utf-8"))
            sorted_steps = sort_steps(workflow_steps(ROOT), rules)
            for s in sorted_steps:
                print(f"{s['class']}\t{s['workflow']}:{s['line']}\trule {s['rule']}\t{s['cmd'].splitlines()[0][:100]}")
            n = sum(1 for s in sorted_steps if s["class"] == "local")
            slow = sum(1 for s in sorted_steps if s["class"] == "slow")
            print(f"local_receipt: {len(sorted_steps)} steps: {n} local ({len(local_steps(ROOT))} distinct), "
                  f"{slow} slow ({len(local_steps(ROOT, 'slow'))} distinct), {len(sorted_steps) - n - slow} the CI's")
        elif args.what == "run":
            path, ran = run(ROOT, only=args.only, cls="slow" if args.slow else "local")
            red = sum(1 for r in ran if r["rc"] != 0)
            print(f"local_receipt: {len(ran) - red} of {len(ran)} steps green, "
                  + (f"receipt {path}" if path else "no receipt written (--only)"))
            return 1 if red or not ran else 0
        elif args.what == "cover":
            rows, problems = cover(ROOT)
            for r in rows:
                print(r)
            kinds = [r.split("\t")[2] for r in rows]
            print(f"local_receipt cover: {len(rows)} local/slow steps mapped to the CI a landing holds green "
                  f"({kinds.count('every-push')} every push, {kinds.count('path-gated')} path-gated, "
                  f"{kinds.count('twin')} twin), {len(problems)} unmapped")
            if problems or not rows:
                raise ReceiptError(f"{len(problems)} step(s) without a CI counterpart (the local receipt is still "
                                   "asked until each has one):\n  " + "\n  ".join(problems or ["no step compared"]))
        else:
            print(check(ROOT, args.base))
    except ReceiptError as e:
        print(f"local_receipt: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
