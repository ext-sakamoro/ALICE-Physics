#!/usr/bin/env python3
"""Tests for scripts/land.py.

Each case builds a throwaway origin (a bare repository) and a clone, makes
commits, and lands them with a Lander whose heavy steps (preflight,
regeneration, checks, CI wait) are recorded instead of run. One rule per case.
"""

from __future__ import annotations

import atexit
import contextlib
import io
import json
import os
import re
import hashlib
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import land  # noqa: E402

# the stand-in CI runs answer at once: the tests poll without the 180-second interval (ApiQuota tests the real rule)
land.FAST_POLL_FOR_TESTS = True

# the landing lock of these tests lives in a throwaway directory, not in the home cache
os.environ[land.LOCK_DIR_ENV] = tempfile.mkdtemp(prefix="land-lock-")
atexit.register(shutil.rmtree, os.environ[land.LOCK_DIR_ENV], True)

# --- the harness guards --------------------------------------------------------------
# A Lander never runs against this checkout (land.py refuses a forbidden root before its
# first git call), and every git / gh that land.py starts goes through a tripwire wrapper:
# an argument or a remote naming a network host, or any gh that is not a test's fake, writes
# TRIPWIRE and exits 97. Isolated fails a test that tripped it.
REAL_ROOT = Path(__file__).resolve().parent.parent
land.FORBIDDEN_ROOTS.add(os.path.realpath(REAL_ROOT))
TRIP_DIR = Path(tempfile.mkdtemp(prefix="land-tripwire-"))
atexit.register(shutil.rmtree, TRIP_DIR, True)
TRIPWIRE = TRIP_DIR / "tripwire"
REAL_GIT = land.pinned_git()   # the same choice as land.py (the first git new enough)
GIT_TRIPWIRE = r"""import os, re, subprocess, sys
REAL, MARKER = @REAL@, @MARKER@
args = sys.argv[1:]
NET = re.compile(r"^(?:(?:https?|ssh|git|ftps?)://|[A-Za-z0-9._-]+@[A-Za-z0-9._-]+:)|github\.com", re.I)


def trip(why):
    with open(MARKER, "a", encoding="utf-8") as fh:
        fh.write(f"git: {why} :: {' '.join(args)}\n")
    print(f"TRIPWIRE git: {why}", file=sys.stderr)
    sys.exit(97)


def local(url):
    url = url.strip()
    if url.startswith("file://"):
        url = url[len("file://"):]
    return bool(url) and not NET.search(url) and (os.path.isabs(url) or os.path.exists(url))


for a in args:
    if NET.search(a) and not a.startswith("file://"):
        trip(f"network argument {a!r}")
# git's main options (git(1), git.c handle_options), before the subcommand:
#   redirect the repository, the work tree, the programs or the config source: land.py never
#   passes them, so any of them trips (with a separate value or `=value`)
REDIRECT = ("-C", "--git-dir", "--work-tree", "--namespace", "--super-prefix", "--exec-path",
            "--config-env", "--shallow-file", "--bare")
#   take a separate value (or `=value`) and are allowed
VALUED = ("-c", "--attr-source", "--list-cmds")
#   flags without a value that change nothing about where git reads or sends
FLAGS = ("-p", "--paginate", "-P", "--no-pager", "--no-replace-objects", "--no-lazy-fetch",
         "--no-optional-locks", "--no-advice", "--literal-pathspecs", "--no-literal-pathspecs",
         "--glob-pathspecs", "--noglob-pathspecs", "--icase-pathspecs")
# anything else before the subcommand (an unknown option, a value missing at the end, an
# informational option such as --version that leaves no subcommand) trips: fail closed
i, cwd = 0, None
while i < len(args) and args[i].startswith("-"):
    opt, eq, _ = args[i].partition("=")
    if opt in REDIRECT:
        trip(f"main option {opt} redirects git")
    if opt in VALUED:
        if eq:
            i += 1
        elif i + 1 < len(args):
            i += 2
        else:
            trip(f"main option {opt} without its value")
    elif args[i] in FLAGS:
        i += 1
    else:
        trip(f"unknown main option {args[i]!r} before the subcommand")
if i >= len(args):
    trip("no subcommand")
sub = args[i]
rest = args[i + 1:]
if sub in ("fetch", "push", "pull", "ls-remote", "clone", "remote") and "--get-url" not in rest \
        and not (sub == "remote" and rest[:1] != ["update"]):
    # the repository is the first argument that is not an option (`push [opts] <repo> [refspec]`);
    # none: origin. It must resolve, as a configured remote, to a local fetch and push URL: a
    # name or path that git cannot resolve trips too (fail closed)
    name = next((x for x in rest if not x.startswith("-")), "origin")
    for q in (["ls-remote", "--get-url", name], ["remote", "get-url", "--push", name]):
        r = subprocess.run([REAL, *(["-C", cwd] if cwd else []), *q], capture_output=True, text=True)
        url = r.stdout.strip()
        if r.returncode != 0 or not url:
            trip(f"{sub}: cannot resolve {name!r} ({' '.join(q)} exit {r.returncode}): fail closed")
        if not local(url):
            trip(f"{sub} reaches {url!r}")
if os.name != "nt":
    os.execv(REAL, [REAL, *args])   # no second process on POSIX
sys.exit(subprocess.call([REAL, *args]))
"""
GH_TRIPWIRE = r"""import sys
with open(@MARKER@, "a", encoding="utf-8") as fh:
    fh.write("gh: " + " ".join(sys.argv[1:]) + "\n")
print("TRIPWIRE gh: a gh that is not a test's fake", file=sys.stderr)
sys.exit(97)
"""
for _name, _src in (("git_tripwire.py", GIT_TRIPWIRE), ("gh_tripwire.py", GH_TRIPWIRE)):
    (TRIP_DIR / _name).write_text(_src.replace("@REAL@", repr(REAL_GIT)).replace("@MARKER@", repr(str(TRIPWIRE))),
                                  encoding="utf-8")
# -I: the wrapper ignores PYTHON* variables and the user's site directory (a hostile
# PYTHONPATH cannot replace it); -S: no site import, a cheaper start (the wrapper runs for
# every git call of land.py in these tests, about 2300 per run)
land.TOOL_OVERRIDE["git"] = [sys.executable, "-I", "-S", str(TRIP_DIR / "git_tripwire.py")]
land.TOOL_OVERRIDE["gh"] = [sys.executable, "-I", "-S", str(TRIP_DIR / "gh_tripwire.py")]


def live_enabled(env) -> bool:
    """live tests (the network) run only when asked for, and never in CI"""
    return env.get("LAND_LIVE_TESTS") == "1" and not env.get("CI")


LIVE_TESTS: list[str] = []


def live(fn):
    """mark a test that reaches the network: skipped unless LAND_LIVE_TESTS=1, always in CI"""
    LIVE_TESTS.append(fn.__qualname__)
    fn.live = True
    return unittest.skipUnless(live_enabled(os.environ), "live test (network): set LAND_LIVE_TESTS=1, "
                                                         "never in CI")(fn)


def assert_local_origin(work: Path, inside: Path) -> None:
    """the effective fetch and push URLs of `work`'s origin (after insteadOf) are a local
    bare repository inside `inside`; AssertionError otherwise"""
    for q in (["remote", "get-url", "--push", "origin"], ["ls-remote", "--get-url", "origin"]):
        url = subprocess.run([REAL_GIT, "-C", str(work), *q], capture_output=True, text=True).stdout.strip()
        path = url[len("file://"):] if url.startswith("file://") else url
        real, root = os.path.realpath(path), os.path.realpath(inside)
        if not (path and os.path.isabs(path) and os.path.isdir(real) and real.startswith(root + os.sep)):
            raise AssertionError(f"the test repository's origin {url!r} ({' '.join(q)}) is not a local "
                                 f"repository inside {inside}: refusing to run the test")
NAME, EMAIL = "Moroya Sakamoto", "sakamoro@alicelaw.net"
ID = ["-c", f"user.name={NAME}", "-c", f"user.email={EMAIL}"]

# Variables a shell may export that change what git does in these tests: the identity
# (git's environment wins over `-c user.*`), the repository or index git works on, and
# injected config. Every test runs with them removed (Isolated) and restored afterwards.
AMBIENT_ENV_RE = re.compile(
    r"^(GIT_(AUTHOR|COMMITTER)_(NAME|EMAIL|DATE)|LAND_IDENTITY|GIT_DIR|GIT_WORK_TREE|GIT_INDEX_FILE"
    r"|GIT_COMMON_DIR|GIT_OBJECT_DIRECTORY|GIT_ALTERNATE_OBJECT_DIRECTORIES|GIT_NAMESPACE"
    r"|GIT_CEILING_DIRECTORIES|GIT_CONFIG.*)$")
DEFAULT_IDENTITY = f"{NAME} <{EMAIL}>"


GATE_STAND_IN = """import os, sys
from pathlib import Path
log = Path(__file__).resolve().parent.parent / "gate.log"
with log.open("a") as f:
    f.write("ARGV " + " ".join(sys.argv[1:]) + "\\n" + sys.stdin.read())
with (log.parent / "gate-env.log").open("a") as f:
    f.write(" ".join(sorted(os.environ)) + "\\n")
sys.exit(int(os.environ.get("GATE_STAND_IN_RC", (Path(__file__).resolve().parent / "rc").read_text().strip()
             if (Path(__file__).resolve().parent / "rc").exists() else "0")))
"""
RUN_PREFLIGHT_STAND_IN = """#!/usr/bin/env bash
echo "$*" >> "$(cd "$(dirname "$0")/.." && pwd)/run-preflight.log"
"""


# the macOS receipt verifier: records its arguments; passes for a tree listed in macos-receipts.txt next to the checkout
RECEIPT_VERIFY_STAND_IN = """import sys
from pathlib import Path
cc = Path(__file__).resolve().parent.parent
with open(cc / "receipt-verify.log", "a") as f:
    f.write(" ".join(sys.argv[1:]) + "\\n")
listed = (cc / "macos-receipts.txt").read_text().split() if (cc / "macos-receipts.txt").exists() else []
if sys.argv[2] in listed:
    print("stand-in: a full receipt made on Darwin arm64")
    sys.exit(0)
print("receipt_verify: no receipt of this tree", file=sys.stderr)
sys.exit(1)
"""


STAND_IN_REPO = "hooks-stand-in"


def stand_in_hooks_checkout(d: Path) -> Path:
    """an account home (d/home) whose .gitconfig sets core.hooksPath into a hooks checkout (d/hooks-checkout) that
    land.py trusts: origin on land.HOOKS_OWNER with the repository name STAND_IN_REPO (the tests set
    land.HOOKS_REPO_SHA256 to its hash), a recording pre-push gate, a recording run-preflight.sh; returns the checkout"""
    cc = d / "hooks-checkout"
    (cc / ".git").mkdir(parents=True)
    (cc / ".git" / "config").write_text(f'[remote "origin"]\n\turl = git@github.com:{land.HOOKS_OWNER}/{STAND_IN_REPO}.git\n')
    (cc / "hooks" / "git-hooks").mkdir(parents=True)
    (cc / "hooks" / "git_pre_push.py").write_text(GATE_STAND_IN)
    (cc / "scripts").mkdir()
    (cc / "scripts" / "run-preflight.sh").write_text(RUN_PREFLIGHT_STAND_IN)
    (cc / "scripts" / "receipt_verify.py").write_text(RECEIPT_VERIFY_STAND_IN)
    (d / "home").mkdir()
    (d / "home" / ".gitconfig").write_text(f"[core]\n\thooksPath = {cc / 'hooks' / 'git-hooks'}\n")
    return cc


class Isolated(unittest.TestCase):
    """Runs each test without the ambient git identity / repository variables and with
    land.py's default identity, whatever the shell exports."""

    def setUp(self):
        saved = {k: v for k, v in os.environ.items() if AMBIENT_ENV_RE.match(k)}
        for k in saved:
            del os.environ[k]
        old_identity = land.IDENTITY
        land.IDENTITY = DEFAULT_IDENTITY

        def restore():
            for k in [k for k in os.environ if AMBIENT_ENV_RE.match(k)]:
                del os.environ[k]
            os.environ.update(saved)
            land.IDENTITY = old_identity
        self.addCleanup(restore)
        self.addCleanup(self.check_tripwire)
        # the throwaway repository every Lander of the test works in
        self.r = Repo()
        self.addCleanup(lambda: self.r.close())
        assert_local_origin(self.r.work, self.r.dir)
        # a stand-in hooks checkout (the real one is the account's; CI has none), found through a stand-in home's
        # global core.hooksPath: its pre-push gate records the lines it is handed and passes, its run-preflight.sh
        # records its arguments and passes
        cc_dir = Path(tempfile.mkdtemp(prefix="land-hooks-"))
        self.addCleanup(shutil.rmtree, cc_dir, True)
        self.cc = stand_in_hooks_checkout(cc_dir)
        self.home = cc_dir / "home"
        saved_hooks = (getattr(land, "HOOKS_HOME", None), getattr(land, "HOOKS_REPO_SHA256", None))
        land.HOOKS_HOME = self.home
        land.HOOKS_REPO_SHA256 = hashlib.sha256(STAND_IN_REPO.encode()).hexdigest()
        self.addCleanup(lambda: (setattr(land, "HOOKS_HOME", saved_hooks[0]), setattr(land, "HOOKS_REPO_SHA256", saved_hooks[1])))

    def check_tripwire(self):
        if TRIPWIRE.exists():
            text = TRIPWIRE.read_text(encoding="utf-8")
            TRIPWIRE.unlink()
            self.fail(f"the network / gh tripwire fired during the test:\n{text}")

    def wf_root(self) -> Path:
        """a throwaway repository holding a copy of this repository's .github (for the tests
        that read the workflows and the evidence classes)"""
        repo = Repo()
        self.addCleanup(repo.close)
        assert_local_origin(repo.work, repo.dir)
        shutil.copytree(REAL_ROOT / ".github", repo.work / ".github", dirs_exist_ok=True)
        return repo.work

    def wf_root_with_legs(self) -> Path:
        """wf_root, with the evidence file declaring matrix legs of the after-landing classes (LEGACY_LEGS): no leg of
        this repository has one since the macOS legs became weekly, and the landing's reading of such a leg (started
        only before the landing, read on main after it) is kept and tested on this copy"""
        root = Isolated.wf_root(self)
        ev = root / ".github" / "ci-evidence.toml"
        text = ev.read_text(encoding="utf-8")
        ev.write_text(text[:text.index("[[legs]]")] + LEGACY_LEGS, encoding="utf-8")
        return root


# the after-landing legs the evidence file declared before the macOS legs became weekly (a fixture: Isolated.wf_root_with_legs)
LEGACY_LEGS = """[[legs]]
workflow = "ci.yml"
job = "test"
matrix = "macos-latest"
class = "after-landing"
events = ["push main", "push ci/**", "pull_request", "workflow_dispatch"]
[[legs]]
workflow = "ci.yml"
job = "test"
matrix = "macos-15-intel"
class = "main-after-landing"
events = ["push main", "schedule"]
[[legs]]
workflow = "ci.yml"
job = "determinism-release"
matrix = "macos-latest"
class = "after-landing"
events = ["push main", "push ci/**", "pull_request", "workflow_dispatch"]
"""


# what a shell might export, all pointing elsewhere
def hostile_env(elsewhere: Path) -> dict[str, str]:
    return {"GIT_COMMITTER_NAME": "Ambient Committer", "GIT_COMMITTER_EMAIL": "ambient@committer.invalid",
            "GIT_AUTHOR_NAME": "Ambient Author", "GIT_AUTHOR_EMAIL": "ambient@author.invalid",
            "GIT_COMMITTER_DATE": "2001-01-01T00:00:00", "GIT_AUTHOR_DATE": "2001-01-01T00:00:00",
            "LAND_IDENTITY": "web-flow <ambient@identity.invalid>",
            "GIT_DIR": str(elsewhere / ".git"), "GIT_WORK_TREE": str(elsewhere),
            "GIT_INDEX_FILE": str(elsewhere / "index"),
            "GIT_CONFIG_COUNT": "2", "GIT_CONFIG_KEY_0": "user.email", "GIT_CONFIG_VALUE_0": "ambient@config.invalid",
            # injected hooks: a commit or a rebase run with them leaves a marker in `elsewhere`
            "GIT_CONFIG_KEY_1": "core.hooksPath", "GIT_CONFIG_VALUE_1": str(elsewhere / "hooks"),
            "GIT_CONFIG_PARAMETERS": "'user.name'='Ambient Config'"}


def hostile_hooks(elsewhere: Path) -> Path:
    """hooks under `elsewhere` that write a marker when git runs them"""
    hooks = elsewhere / "hooks"
    hooks.mkdir(parents=True, exist_ok=True)
    marker = elsewhere / "hook-ran"
    for name in ("pre-commit", "post-commit", "post-rewrite"):
        h = hooks / name
        h.write_text(f"#!/bin/sh\necho {name} >> '{marker.as_posix()}'\n", encoding="utf-8")
        h.chmod(0o755)
    return marker


def git(cwd: Path, *args: str) -> str:
    r = subprocess.run(["git", *ID, *args], cwd=cwd, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"git {args}: {r.stderr}")
    return r.stdout.strip()


def write(root: Path, rel: str, text: str) -> None:
    p = root / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text, encoding="utf-8")


def commit(root: Path, files: dict[str, str], msg: str, author: str = f"{NAME} <{EMAIL}>") -> str:
    for rel, text in files.items():
        write(root, rel, text)
    git(root, "add", "-A")
    git(root, "commit", "-q", "--author", author, "-m", msg)
    return git(root, "rev-parse", "HEAD")


# --- a stand-in for ALICE-Law (check_law_state clones it and runs its land_law_state.py) ------
# The fake script exits with the code in its own `rc` file and appends what it was started with
# (its argv, the git and gh its PATH resolves, the forced config it received) to `record`.
FAKE_LAW_STATE = r"""import json, os, shutil, sys
here = os.path.dirname(os.path.abspath(__file__))
rc = int(open(os.path.join(here, "rc"), encoding="utf-8").read())
record = open(os.path.join(here, "record"), encoding="utf-8").read().strip()
if record:
    n = int(os.environ.get("GIT_CONFIG_COUNT", "0"))
    with open(record, "a", encoding="utf-8") as fh:
        fh.write(json.dumps({"argv": sys.argv[1:], "cwd": os.getcwd(),
                             "git": os.path.realpath(shutil.which("git") or ""),
                             "config": [[os.environ.get(f"GIT_CONFIG_KEY_{i}"), os.environ.get(f"GIT_CONFIG_VALUE_{i}")]
                                        for i in range(n)]}) + "\n")
if rc == 52:
    # a child that left the script's process group and keeps its stdout and stderr open: stopping the group
    # does not reach it, and reading to the end of the pipes would wait for it
    import subprocess, time
    kw = {"start_new_session": True} if os.name != "nt" else {"creationflags": subprocess.DETACHED_PROCESS}
    subprocess.Popen([sys.executable, "-c", "import time; time.sleep(45)"], **kw)
    time.sleep(60)
    sys.exit(0)
if rc == 51:
    # a script that starts a child of its own and does not answer: the child writes a heartbeat
    # file (its path in the `beat` file next to the script) until it is stopped or 60 s pass
    import subprocess, time
    beat = open(os.path.join(here, "beat"), encoding="utf-8").read().strip()
    subprocess.Popen([sys.executable, "-c",
                      "import sys, time\nfor _ in range(600):\n    open(sys.argv[1], 'w').write(str(time.time()))\n    time.sleep(0.1)",
                      beat])
    time.sleep(60)
    sys.exit(0)
if rc == 50:
    # a script that does not answer (a GitHub read that hangs)
    import time
    time.sleep(60)
    sys.exit(0)
if rc in (40, 41, 42):
    # 40: the report-only Law (exit 0 with `state moves: yes`); 41: exit 0 printing both
    # verdicts; 42: exit 1 printing `state moves: no`
    print("land_law_state: state moves: " + ("no" if rc == 42 else "yes"))
    if rc != 42:
        print("  ALICE-Physics: pass 9 -> 10, unverified 3 -> 2")
    if rc == 41:
        print("land_law_state: state moves: no")
    print("land_law_state: 16 manifests read for 18 crates, 224 gates compared, 0 findings (candidates: ALICE-Physics)")
    sys.exit(1 if rc == 42 else 0)
trailing = rc in (30, 31)
if trailing:
    rc -= 30
# 21 and 31: `state moves: yes` with exit 0 (the padding of 20 and 30 around the moving verdict)
reported = rc == 21 or (trailing and rc == 1)
if rc in (20, 21):
    # the real script's note lines (one per manifest) come before the verdict and run past
    # 3000 bytes: the verdict is the last thing printed
    for i in range(60):
        print(f"note: ALICE-Crate{i:02d}: alice-law-conformance.toml: 82 anchor(s) checked (evidence 59, mutant 2, note 21)")
    rc -= 20
if rc in (10, 11):
    # an exit 0 / 1 without the verdict line (a crash before the comparison, a stray exit)
    print("Traceback (most recent call last):\n  File \"land_law_state.py\", line 1\nRuntimeError: boom", file=sys.stderr)
    sys.exit(rc - 10)
if rc == 1:
    print("land_law_state: state moves: yes")
    print("  ALICE-Physics: pass 9 -> 10, unverified 3 -> 2")
elif rc == 2:
    print("land_law_state: state not computed (1 finding(s) in the manifests)", file=sys.stderr)
else:
    print("land_law_state: state moves: no")
print("land_law_state: 16 manifests read for 18 crates, 224 gates compared (candidates: ALICE-Physics)")
if trailing:
    # more than 3000 bytes on stderr after the verdict (warnings printed late): the verdict is
    # then neither the last line nor within the last 3000 bytes of the combined output
    for i in range(60):
        print(f"warning: ALICE-Crate{i:02d}: a late note that runs past the verdict line (padding to 3000 bytes)", file=sys.stderr)
sys.exit(0 if reported else rc)
"""


def fake_law(rc: int, record: Path | None = None, script: bool = True) -> str:
    """a throwaway ALICE-Law repository (main) whose scripts/land_law_state.py exits `rc`"""
    d = Path(tempfile.mkdtemp(prefix="fake-law-"))
    atexit.register(shutil.rmtree, d, True)
    # built without the ambient git variables: at import (AmbientEnv's child process) they
    # point git at another repository, and the fixture is not what is under test
    saved = {k: os.environ.pop(k) for k in [k for k in os.environ if AMBIENT_ENV_RE.match(k)]}
    try:
        subprocess.run(["git", "init", "-q", "-b", "main", str(d)], check=True)
        git(d, "config", "maintenance.auto", "false")
        files = {"README.md": "fake ALICE-Law\n"}
        if script:
            files.update({"scripts/land_law_state.py": FAKE_LAW_STATE, "scripts/rc": f"{rc}\n",
                          "scripts/record": f"{record or ''}\n"})
        commit(d, files, "fake law")
    finally:
        os.environ.update(saved)
    return str(d)


# made once at import, in the ambient environment (a test may later put a hostile git first on PATH)
_LAW_OK = fake_law(0)


def law_ok() -> str:
    """the fake ALICE-Law whose state never moves (every landing test that does not test the gate)"""
    return _LAW_OK


class FakeLander(land.Lander):
    """Heavy steps recorded; regeneration writes a ledger derived from src/."""

    def __init__(self, *a, ci_result: str = "success", before_push=None, lock_wait=None, **k):
        super().__init__(*a, log=lambda *_: None, **k)
        if lock_wait is not None:
            self.lock_wait_seconds = lock_wait
        self.calls: list[str] = []
        self.ci_result = ci_result
        # main moves: one hook per round, fired at the first fetch after each round of checks
        if before_push is None:
            self.moves = []
        elif isinstance(before_push, list):
            self.moves = list(before_push)
        else:
            self.moves = [before_push]
        self.fired = 0
        self.lock_poll_seconds = 0.05
        # the test origin is a local bare repository: its own URL is the expected remote
        self.expected_remote_urls = (self.git("config", "--get", "remote.origin.url"),)
        # the Law state gate reads a local fake (the GitHub URL would trip the network tripwire)
        self.law_url = law_ok()
        self.public = False   # (a private repository unless a test says otherwise: PublicLander)

    def run_preflight(self):
        self.preflight_runs += 1
        self.calls.append("preflight")

    def regenerate(self):
        self.calls.append("regenerate")
        src = sorted(p.name for p in (self.root / "src").glob("*.rs"))
        write(self.root, "docs/integration-status.md", "ledger: " + ", ".join(src) + "\n")

    def run_checks(self):
        self.calls.append("checks")
        self.check_changelog()

    def local_receipt_gap(self):
        self.calls.append("local_receipt")
        return getattr(self, "local_gap", None)

    def ci_cover_gap(self):
        self.calls.append("ci_cover")
        return getattr(self, "cover_gap", None)

    def run_compile_check(self):
        self.calls.append("compile")

    def rebase(self):
        self.calls.append("rebase")
        super().rebase()

    def wait_evidence(self, ref, sha):
        self.calls.append(f"wait_evidence {ref}")
        self.evidenced = getattr(self, "evidenced", []) + [sha]
        if self.ci_result != "success":
            raise land.LandError(f"CI on {ref} ended `{self.ci_result}`")
        self.record.append("evidence: ci.yml run 1 success")

    def check_gh_auth(self):
        self.calls.append("gh-auth")

    def api_commit_identity(self, sha):
        # the GitHub API stand-in: the commit as the remote holds it
        self.calls.append("api")
        return tuple(self.git("log", "-1", "--format=%an%x00%ae%x00%cn%x00%ce", f"{self.upstream()}").split("\0")) \
            if self.git("rev-parse", self.upstream()) == sha else ("?", "?", "?", "?")

    def fetch(self):
        if self.moves and self.fired < self.calls.count("checks"):
            self.fired += 1
            self.moves.pop(0)()
        super().fetch()


class Repo:
    """origin (bare) + `upstream` clone (other sessions) + `work` clone (ours)."""

    def __init__(self, gitattributes: bool = True):
        self.dir = Path(tempfile.mkdtemp())
        self.origin = self.dir / "origin.git"
        subprocess.run(["git", "init", "-q", "--bare", "-b", "main", str(self.origin)], check=True)
        # a commit, rebase, merge or received push starts `git maintenance run --auto --detach`;
        # it can still pack refs or write into .git while a test reads them or the directory is
        # removed
        git(self.origin, "config", "maintenance.auto", "false")
        self.upstream = self.dir / "upstream"
        subprocess.run(["git", "clone", "-q", str(self.origin), str(self.upstream)], check=True,
                       capture_output=True)
        git(self.upstream, "checkout", "-q", "-b", "main")
        git(self.upstream, "config", "maintenance.auto", "false")
        commit(self.upstream, {"src/a.rs": "fn a() {}\n",
                                "scripts/lib-test-exempt.txt": "src/b.rs fixture for the landing steps\n", "CHANGELOG.md": "# Changelog\n\n## [Unreleased]\n\n- start\n",
                               # the inputs of a path-gated workflow: what docs_only() excludes
                               ".github/paths/w.txt": "src/**\nREADME.md\ndocs/PUBLIC_API_SNAPSHOT.txt\ndocs/wiring-status.md\n",
                               "docs/integration-status.md": "ledger: a.rs\n",
                               **({".gitattributes": "CHANGELOG.md merge=union\n"} if gitattributes else {})},
               "init")
        git(self.upstream, "push", "-q", "origin", "main")
        self.work = self.dir / "work"
        subprocess.run(["git", "clone", "-q", str(self.origin), str(self.work)], check=True, capture_output=True)
        git(self.work, "config", "maintenance.auto", "false")

    def lander(self, **k) -> FakeLander:
        return FakeLander(self.work, "T-1", **k)

    def origin_head(self) -> str:
        return git(self.upstream, "ls-remote", "origin", "main").split()[0]

    def push_upstream(self, files: dict[str, str], msg: str) -> None:
        git(self.upstream, "pull", "-q", "--rebase", "origin", "main")
        commit(self.upstream, files, msg)
        git(self.upstream, "push", "-q", "origin", "main")

    def close(self):
        shutil.rmtree(self.dir, ignore_errors=True)


class PublicLander(FakeLander):
    """a public repository: the prepass runs locally and the landing waits for the CI receipt of the exact SHA"""

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.public = True

    def run_cheap(self):
        self.preflight_runs += 1
        self.calls.append("cheap")

    def check_macos_receipt(self, trees):
        self.calls.append("macos_receipt")
        self.macos_trees = trees

    def ci_receipt(self, ref, sha):
        self.calls.append(f"ci_receipt {ref}")
        self.receipted = getattr(self, "receipted", []) + [sha]


class PublicLanding(Isolated):
    CL = "# Changelog\n\n## [Unreleased]\n\n- start\n- b\n"

    def lander(self, **k) -> PublicLander:
        return PublicLander(self.r.work, "T-1", **k)

    def test_a_public_repository_lands_on_the_ci_receipt_without_the_local_preflight(self):
        commit(self.r.work, {"src/b.rs": "x\n", "CHANGELOG.md": self.CL}, "feat: b")
        lander = self.lander()
        sha = lander.land()
        self.assertNotIn("preflight", lander.calls)
        self.assertIn("cheap", lander.calls)
        self.assertLess(lander.calls.index("wait_evidence ci/T-1"), lander.calls.index("ci_receipt ci/T-1"))
        self.assertEqual(lander.receipted, [sha], "the receipt is for the landed SHA itself")
        self.assertEqual(self.r.origin_head(), sha)

    def test_a_documents_only_move_gathers_the_evidence_again(self):
        commit(self.r.work, {"src/b.rs": "x\n", "CHANGELOG.md": self.CL}, "feat: b")
        lander = self.lander(before_push=lambda: self.r.push_upstream({"docs/oracle-status.md": "regenerated\n"},
                                                                      "docs: oracle-status"))
        sha = lander.land()
        self.assertEqual(lander.calls.count("ci_receipt ci/T-1"), 2, lander.calls)
        self.assertEqual(lander.receipted[-1], sha)
        self.assertNotIn("reason: docs-only-moved", lander.record)
        self.assertNotIn("preflight", lander.calls)

    def test_a_refused_receipt_lands_nothing(self):
        commit(self.r.work, {"src/b.rs": "x\n", "CHANGELOG.md": self.CL}, "feat: b")
        before = self.r.origin_head()

        class Refused(PublicLander):
            def ci_receipt(self, ref, sha):
                raise land.LandError("no CI receipt")
        with self.assertRaisesRegex(land.LandError, "no CI receipt"):
            Refused(self.r.work, "T-1").land()
        self.assertEqual(self.r.origin_head(), before)

    def test_a_private_repository_keeps_the_local_preflight(self):
        commit(self.r.work, {"src/b.rs": "x\n", "CHANGELOG.md": self.CL}, "feat: b")
        lander = self.r.lander()
        lander.land()
        self.assertIn("preflight", lander.calls)
        self.assertNotIn("cheap", lander.calls)
        self.assertFalse(any(c.startswith("ci_receipt") for c in lander.calls))


class MacosReceipt(Isolated):
    """the hosted macOS test legs run weekly: a public landing asks for a full preflight made on an arm64 Mac"""
    CL = PublicLanding.CL

    def lander(self, **k) -> PublicLander:
        return PublicLander(self.r.work, "T-1", **k)

    def test_a_public_landing_asks_for_it_before_the_push(self):
        commit(self.r.work, {"src/b.rs": "x\n", "CHANGELOG.md": self.CL}, "feat: b")
        lander = self.lander()
        lander.land()
        self.assertLess(lander.calls.index("macos_receipt"), lander.calls.index("wait_evidence ci/T-1"))
        self.assertEqual(len(lander.macos_trees), 2)

    def test_without_it_nothing_lands(self):
        commit(self.r.work, {"src/b.rs": "x\n", "CHANGELOG.md": self.CL}, "feat: b")
        before = self.r.origin_head()

        class NoMac(PublicLander):
            def check_macos_receipt(self, trees):
                land.Lander.check_macos_receipt(self, trees)
        with self.assertRaisesRegex(land.LandError, "arm64 Mac"):
            NoMac(self.r.work, "T-1").land()
        self.assertEqual(self.r.origin_head(), before)

    def test_every_missing_receipt_is_named_in_the_first_refusal(self):
        commit(self.r.work, {"src/b.rs": "x\n", "CHANGELOG.md": self.CL}, "feat: b")
        before = self.r.origin_head()
        local = ("local_receipt: 2 step(s) without a CI counterpart (the local receipt is still asked until each has one):\n"
                 "  - no receipt for the code of HEAD (abc)\n  - no slow receipt for the code of HEAD (abc)")

        class NoMac(PublicLander):
            def check_macos_receipt(self, trees):
                self.calls.append("macos_receipt")
                land.Lander.check_macos_receipt(self, trees)
        lander = NoMac(self.r.work, "T-1")
        lander.cover_gap = local
        with self.assertRaises(land.LandError) as refused:
            lander.land()
        said = str(refused.exception)
        self.assertRegex(said, r"^2 of the receipts this landing asks for are missing or not green")
        self.assertIn("  [1] local_receipt: 2 step(s) without a CI counterpart (the local receipt is still asked until each "
                      "has one):\n        - no receipt for the code", said)
        self.assertIn("      - no slow receipt for the code of HEAD", said)
        self.assertIn("  [2] no full preflight made on an arm64 Mac for this landing", said)
        self.assertLess(lander.calls.index("ci_cover"), lander.calls.index("macos_receipt"))
        self.assertNotIn("local_receipt", lander.calls, "the public ci lane does not ask the local receipt")
        self.assertNotIn("cheap", lander.calls)
        self.assertEqual(self.r.origin_head(), before)
        # one missing: named alone, and the other was still asked
        tree = git(self.r.work, "rev-parse", "HEAD^{tree}")
        for gap, listed, want in ((local, [tree], r"^1 of the receipts this landing asks for is missing.*\n  \[1\] local_receipt: "),
                                  (None, [], r"^1 of the receipts .* is missing.*\n  \[1\] no full preflight made on an arm64 Mac")):
            with self.subTest(local=bool(gap)):
                (self.cc / "macos-receipts.txt").write_text("\n".join(listed))
                lander = NoMac(self.r.work, "T-1")
                lander.cover_gap = gap
                with self.assertRaisesRegex(land.LandError, want) as refused:
                    lander.land()
                self.assertNotIn("[2]", str(refused.exception))
                self.assertEqual(lander.calls.count("ci_cover"), 1)
                self.assertEqual(lander.calls.count("macos_receipt"), 1)
                self.assertEqual(self.r.origin_head(), before)

    def test_the_local_receipt_is_asked_of_the_checkout_s_script_against_the_landing_branch(self):
        lander = self.lander()
        script = lander.root / "scripts" / "local_receipt.py"
        script.parent.mkdir(exist_ok=True)
        script.write_text("import sys\nprint(' '.join(sys.argv[1:]))\nsys.exit(0)\n", encoding="utf-8")
        logged = []
        lander.log = logged.append
        self.assertIsNone(land.Lander.local_receipt_gap(lander))
        self.assertIn("check --base origin/main", logged)
        script.write_text("import sys\nprint('local_receipt: 2 receipts are missing or not green:', file=sys.stderr)\n"
                          "print('  - no receipt', file=sys.stderr)\nprint('  - no slow receipt', file=sys.stderr)\nsys.exit(1)\n",
                          encoding="utf-8")
        self.assertEqual(land.Lander.local_receipt_gap(lander),
                         "local_receipt: 2 receipts are missing or not green:\n  - no receipt\n  - no slow receipt")
        script.write_text("import sys\nsys.exit(3)\n", encoding="utf-8")
        self.assertRegex(land.Lander.local_receipt_gap(lander), r"local_receipt\.py check --base origin/main` failed \(exit 3\)")
        script.unlink()
        self.assertIsNotNone(land.Lander.local_receipt_gap(lander), "no script is not a pass")

    def test_a_private_landing_asks_for_the_local_receipt_and_refuses_without_it(self):
        commit(self.r.work, {"src/b.rs": "x\n", "CHANGELOG.md": self.CL}, "feat: b")
        before = self.r.origin_head()
        lander = self.r.lander()
        lander.local_gap = "local_receipt: no receipt for the code of HEAD (abc)"
        with self.assertRaisesRegex(land.LandError, r"^1 of the receipts .*\n  \[1\] local_receipt: no receipt"):
            lander.land()
        self.assertNotIn("preflight", lander.calls)
        self.assertEqual(self.r.origin_head(), before)

    def test_a_public_landing_lands_on_the_ci_receipt_without_the_local_receipt(self):
        # the public ci lane: the CI receipt and the mapping check, no local receipt (a missing one does not stop it)
        commit(self.r.work, {"src/b.rs": "x\n", "CHANGELOG.md": self.CL}, "feat: b")
        lander = self.lander()
        lander.local_gap = "local_receipt: no receipt for the code of HEAD (abc)"
        sha = lander.land()
        self.assertEqual(self.r.origin_head(), sha)
        self.assertIn("ci_cover", lander.calls)
        self.assertNotIn("local_receipt", lander.calls)
        self.assertIn("macos_receipt", lander.calls, "the arm64 Mac receipt is still asked")
        self.assertEqual(lander.receipted, [sha], "and the CI receipt of the landed SHA")

    def test_a_public_landing_with_a_step_without_a_ci_counterpart_lands_nothing(self):
        commit(self.r.work, {"src/b.rs": "x\n", "CHANGELOG.md": self.CL}, "feat: b")
        before = self.r.origin_head()
        lander = self.lander()
        lander.cover_gap = "local_receipt: 1 step(s) without a CI counterpart (the local receipt is still asked until each has one)"
        with self.assertRaisesRegex(land.LandError, r"^1 of the receipts .*\n  \[1\] local_receipt: 1 step\(s\) without a CI"):
            lander.land()
        self.assertEqual(self.r.origin_head(), before)

    def test_a_direct_landing_of_a_public_repository_still_asks_the_local_receipt(self):
        lander = self.lander()
        lander.direct_reason = "revert the red main"
        lander.local_gap = "local_receipt: no receipt for the code of HEAD (abc)"
        with self.assertRaisesRegex(land.LandError, r"\[1\] local_receipt: no receipt"):
            land.Lander.check_receipts(lander, "a" * 40, [])
        self.assertEqual(lander.calls, ["local_receipt"])

    def test_the_private_lane_asks_the_local_receipt_and_not_the_mapping(self):
        lander = self.r.lander()
        lander.local_gap = "local_receipt: no receipt for the code of HEAD (abc)"
        with self.assertRaisesRegex(land.LandError, r"\[1\] local_receipt: no receipt"):
            land.Lander.check_receipts(lander, "a" * 40, [])
        self.assertEqual(lander.calls, ["local_receipt"])

    def test_the_mapping_is_asked_of_the_checkout_s_script_and_only_its_summary_with_0_unmapped_passes(self):
        lander = self.lander()
        script = lander.root / "scripts" / "local_receipt.py"
        script.parent.mkdir(exist_ok=True)
        logged = []
        lander.log = logged.append
        ok = "local_receipt cover: 144 local/slow steps mapped to the CI a landing holds green (132 every push, 11 path-gated, 1 twin), 0 unmapped"
        cases = (
            (f"print({ok!r})\nsys.exit(0)", None),
            ("print('local_receipt: 1 step(s) without a CI counterpart', file=sys.stderr)\nsys.exit(1)",
             r"^local_receipt: 1 step\(s\) without a CI counterpart$"),
            ("sys.exit(0)", r"cover` failed \(exit 0\) and said nothing"),        # no summary: nothing compared
            (f"print({ok.replace(' 0 unmapped', ' 3 unmapped')!r})\nsys.exit(0)", r"failed \(exit 0\)"),
            ("sys.exit(3)", r"cover` failed \(exit 3\)"),
        )
        for body, want in cases:
            with self.subTest(body=body):
                script.write_text("import sys\n" + body + "\n", encoding="utf-8")
                got = land.Lander.ci_cover_gap(lander)
                if want is None:
                    self.assertIsNone(got)
                else:
                    self.assertRegex(got, want)
        self.assertIn(f"{sys.executable} scripts/local_receipt.py cover".split(" ", 1)[1], " ".join(logged))
        script.unlink()
        self.assertIsNotNone(land.Lander.ci_cover_gap(lander), "no script is not a pass")

    def test_a_private_landing_does_not_ask_for_it(self):
        commit(self.r.work, {"src/b.rs": "x\n", "CHANGELOG.md": self.CL}, "feat: b")
        lander = self.r.lander()
        lander.land()
        self.assertNotIn("macos_receipt", lander.calls)

    def real(self, listed: list[str]):
        (self.cc / "macos-receipts.txt").write_text("\n".join(listed))
        lander = self.lander()
        land.Lander.check_macos_receipt(lander, ["a" * 40, "b" * 40])
        return lander

    def test_the_verifier_is_asked_for_a_full_darwin_arm64_receipt(self):
        lander = self.real(["a" * 40])
        args = (self.cc / "receipt-verify.log").read_text().splitlines()
        self.assertEqual(len(args), 1, "the first tree passed: the second is not asked")
        self.assertIn("a" * 40 + " --mode full --platform Darwin arm64 --min-compared 1", args[0])
        self.assertTrue(any("macOS receipt" in r for r in lander.record))

    def test_the_tree_with_the_ledger_commit_is_accepted_too(self):
        self.real(["b" * 40])
        self.assertEqual(len((self.cc / "receipt-verify.log").read_text().splitlines()), 2)

    def test_no_receipt_for_either_tree_is_a_refusal(self):
        with self.assertRaisesRegex(land.LandError, "no full preflight made on an arm64 Mac"):
            self.real([])

    def rebased_on(self, upstream_files: dict[str, str]):
        """the author's tip has a receipt; the upstream moved by `upstream_files` first, so the landing rebases"""
        commit(self.r.work, {"src/b.rs": "x\n", "CHANGELOG.md": self.CL}, "feat: b")
        author_tree = git(self.r.work, "rev-parse", "HEAD^{tree}")
        self.r.push_upstream(upstream_files, "upstream moved")
        (self.cc / "macos-receipts.txt").write_text(author_tree)

        class RealMac(PublicLander):
            def check_macos_receipt(self, trees):
                land.Lander.check_macos_receipt(self, trees)
        return RealMac(self.r.work, "T-1"), author_tree

    def test_a_rebase_that_brings_only_docs_keeps_the_author_receipt(self):
        lander, author_tree = self.rebased_on({"docs/notes.md": "n\n", "docs/oracle-status.md": "o\n",
                                               "README.md": "r\n", "crates/x/README.md": "x\n"})
        sha = lander.land()
        self.assertEqual(self.r.origin_head(), sha)
        self.assertNotEqual(git(self.r.work, "rev-parse", f"{sha}^{{tree}}"), author_tree, "the landing rebased")
        self.assertTrue(any(r.startswith("macOS receipt: tree " + author_tree[:12]) for r in lander.record),
                        lander.record)

    def test_a_rebase_that_brings_anything_the_preflight_reads_refuses_the_author_receipt(self):
        for files in ({"src/other.rs": "o\n"}, {"member/src/lib.rs": "m\n"}, {"Cargo.toml": "[package]\n"},
                      {"tests/new.rs": "t\n"}, {"tests/fixtures/golden.bin": "g\n"}, {"examples/e.rs": "e\n"},
                      {"benches/b.rs": "b\n"}, {"fuzz/fuzz_targets/f.rs": "f\n"}, {"build.rs": "fn main() {}\n"},
                      {"rust-toolchain.toml": "[toolchain]\n"}, {".cargo/config.toml": "[build]\n"},
                      {"scripts/preflight.sh": "#!/bin/sh\n"}, {".github/workflows/ci.yml": "on: push\n"},
                      {"docs/notes.md": "n\n", "scripts/tool.py": "t\n"}):
            with self.subTest(files=files):
                self.tearDown_repo()
                lander, author_tree = self.rebased_on(files)
                before = self.r.origin_head()
                with self.assertRaisesRegex(land.LandError, "no full preflight made on an arm64 Mac"):
                    lander.land()
                self.assertEqual(self.r.origin_head(), before)
                self.assertTrue(any(f"tree {author_tree[:12]} not used" in r for r in lander.record), lander.record)
                asked = (self.cc / "receipt-verify.log").read_text().split()
                self.assertNotIn(author_tree, asked, "a tree the Mac did not run is never asked for")

    def tearDown_repo(self):
        """a fresh repository and a fresh verifier log for each sub-case"""
        self.r.close()
        self.r = Repo()
        assert_local_origin(self.r.work, self.r.dir)
        log = self.cc / "receipt-verify.log"
        if log.exists():
            log.unlink()

    def test_what_cannot_change_the_preflight(self):
        for path, want in (("docs/a.md", True), ("docs/PUBLIC_API_SNAPSHOT.txt", True), ("README.md", True),
                           ("crates/x/README.md", True), ("CHANGELOG.md", True), ("src/a.rs", False),
                           ("tests/fixtures/a.json", False), ("rust-toolchain.toml", False), (".cargo/config.toml", False),
                           ("scripts/preflight.sh", False), (".github/workflows/ci.yml", False), ("Cargo.lock", False),
                           ("docs", False), ("src/docs/a.rs", False), ("a.md.rs", False)):
            with self.subTest(path=path):
                self.assertEqual(land.cannot_change_preflight(path), want)

    def test_no_rust_source_reads_a_path_the_rule_lets_through(self):
        """the rule holds only while no Rust file (compiled or run by the preflight) names a docs/ or .md path"""
        root = Path(land.__file__).resolve().parent.parent
        files = subprocess.run(["git", "ls-files", "-z", "*.rs"], cwd=root, capture_output=True,
                               check=True).stdout.decode("utf-8").split("\0")
        files = [f for f in files if f]
        self.assertGreater(len(files), 100, "the Rust sources were not listed")
        literal = re.compile(r'"[^"\n]*(?:docs/|\.md\b)[^"\n]*"')
        hits = []
        for f in files:
            for n, line in enumerate((root / f).read_text(encoding="utf-8", errors="replace").splitlines(), 1):
                code = line.split("//", 1)[0]
                if literal.search(code):
                    hits.append(f"{f}:{n}")
        self.assertEqual(hits, [], "a Rust file names a docs/ or .md path: narrow cannot_change_preflight")


class ReceiptClass(Isolated):
    """the public ci lane asks the hooks checkout's scripts/receipt_class.py for the repository's class: per-land
    lands on the CI receipt without the arm64 Mac receipt (the weekly macOS legs carry the Mac, scripts/weekly_full.py
    shows a red or missing one; the Mac-only checks run weekly and do not block a landing); anything else, and any class that
    cannot be read, is full (the Mac receipt is asked, as before); the private and --direct lanes never read it"""
    CL = PublicLanding.CL
    SLUG = "someone/ALICE-Physics"

    def stand_in(self, out: str = "per-land", rc: int = 0, weekly: bool = True, tool: bool = True) -> None:
        scripts = self.cc / "scripts"
        if tool:
            (scripts / "receipt_class.py").write_text(
                "import sys, pathlib\n"
                "log = pathlib.Path(__file__).resolve().parent.parent / 'receipt-class.log'\n"
                "with open(log, 'a', encoding='utf-8') as f:\n"
                "    f.write(' '.join(sys.argv[1:]) + '\\n')\n"
                f"sys.stdout.write({out!r})\n"
                f"sys.exit({rc})\n", encoding="utf-8")
        if weekly:
            (scripts / "weekly_full.py").write_text("raise SystemExit(0)\n", encoding="utf-8")

    def asked(self) -> list[str]:
        log = self.cc / "receipt-class.log"
        return log.read_text(encoding="utf-8").splitlines() if log.exists() else []

    def public(self, slug: str | None = SLUG) -> PublicLander:
        lander = PublicLander(self.r.work, "T-1")
        if slug is not None:
            lander.slug = lambda: slug
        return lander

    def test_per_land_skips_the_mac_receipt_and_keeps_the_ci_cover_check(self):
        self.stand_in("per-land\n")
        lander = self.public()
        land.Lander.check_receipts(lander, "a" * 40, [])
        self.assertIn("ci_cover", lander.calls)
        self.assertNotIn("macos_receipt", lander.calls)
        self.assertNotIn("local_receipt", lander.calls)
        self.assertEqual(self.asked(), ["class ALICE-Physics"], "asked once, by the repository's name")
        said = [r for r in lander.record if r.startswith("macOS receipt: not asked")]
        self.assertEqual(len(said), 1, lander.record)
        self.assertIn("per-land", said[0])
        self.assertIn("weekly", said[0])

    def test_per_land_still_refuses_a_missing_ci_counterpart(self):
        self.stand_in("per-land\n")
        lander = self.public()
        lander.cover_gap = "local_receipt: 1 step(s) without a CI counterpart"
        with self.assertRaisesRegex(land.LandError, r"^1 of the receipts .*\n  \[1\] local_receipt: 1 step"):
            land.Lander.check_receipts(lander, "a" * 40, [])
        self.assertNotIn("macos_receipt", lander.calls)

    def test_full_asks_the_mac_receipt(self):
        self.stand_in("full\n")
        lander = self.public()
        land.Lander.check_receipts(lander, "a" * 40, [])
        self.assertIn("macos_receipt", lander.calls)
        self.assertEqual(self.asked(), ["class ALICE-Physics"])

    def test_a_class_that_cannot_be_read_is_full_and_says_why(self):
        cases = (
            ("no reader", dict(tool=False), r"receipt_class\.py"),
            ("no weekly surfacing", dict(weekly=False), r"weekly_full\.py"),
            ("exit 1", dict(out="per-land\n", rc=1), r"exit 1"),
            ("garbage", dict(out="banana\n"), r"banana"),
            ("two lines", dict(out="per-land\nper-land\n"), r"per-land"),
            ("nothing", dict(out=""), r"said nothing|''"),
        )
        for name, kw, why in cases:
            with self.subTest(name):
                for f in ("receipt_class.py", "weekly_full.py"):
                    (self.cc / "scripts" / f).unlink(missing_ok=True)
                self.stand_in(**kw)
                lander = self.public()
                land.Lander.check_receipts(lander, "a" * 40, [])
                self.assertIn("macos_receipt", lander.calls, "fail closed: the Mac receipt is asked")
                line = [r for r in lander.record if r.startswith("receipt class: full")]
                self.assertEqual(len(line), 1, lander.record)
                self.assertRegex(line[0], why)

    def test_a_mac_receipt_is_still_refused_when_the_class_cannot_be_read(self):
        self.stand_in(out="banana\n")
        lander = self.public()

        def real(trees):
            lander.calls.append("macos_receipt")
            land.Lander.check_macos_receipt(lander, trees)
        lander.check_macos_receipt = real
        with self.assertRaisesRegex(land.LandError, "no full preflight made on an arm64 Mac"):
            land.Lander.check_receipts(lander, "a" * 40, [])

    def test_an_origin_that_names_no_repository_is_full_and_the_reader_is_not_asked(self):
        self.stand_in("per-land\n")
        for slug in (None, "", "/tmp/somewhere/origin.git", "ALICE-Physics", "a/b/c"):
            with self.subTest(slug=slug):
                lander = self.public(slug=slug)
                land.Lander.check_receipts(lander, "a" * 40, [])
                self.assertIn("macos_receipt", lander.calls)
                self.assertEqual(self.asked(), [])
                self.assertTrue(any(r.startswith("receipt class: full") and "origin" in r for r in lander.record),
                                lander.record)

    def test_the_private_lane_never_reads_the_class(self):
        self.stand_in("per-land\n")
        lander = self.r.lander()
        lander.slug = lambda: self.SLUG
        lander.local_gap = "local_receipt: no receipt for the code of HEAD (abc)"
        with self.assertRaisesRegex(land.LandError, r"\[1\] local_receipt: no receipt"):
            land.Lander.check_receipts(lander, "a" * 40, [])
        self.assertEqual(lander.calls, ["local_receipt"])
        self.assertEqual(self.asked(), [])

    def test_the_direct_lane_never_reads_the_class(self):
        self.stand_in("per-land\n")
        lander = self.public()
        lander.direct_reason = "revert the red main"
        lander.local_gap = "local_receipt: no receipt for the code of HEAD (abc)"
        with self.assertRaisesRegex(land.LandError, r"\[1\] local_receipt: no receipt"):
            land.Lander.check_receipts(lander, "a" * 40, [])
        self.assertEqual(lander.calls, ["local_receipt"])
        self.assertEqual(self.asked(), [])

    def test_a_per_land_public_landing_lands_on_the_ci_receipt_with_no_mac_receipt(self):
        self.stand_in("per-land\n")
        commit(self.r.work, {"src/b.rs": "x\n", "CHANGELOG.md": self.CL}, "feat: b")
        (self.cc / "macos-receipts.txt").write_text("")

        class NoMac(PublicLander):
            def check_macos_receipt(self, trees):
                self.calls.append("macos_receipt")
                land.Lander.check_macos_receipt(self, trees)
        lander = NoMac(self.r.work, "T-1")
        lander.slug = lambda: self.SLUG
        sha = lander.land()
        self.assertEqual(self.r.origin_head(), sha)
        self.assertNotIn("macos_receipt", lander.calls)
        self.assertEqual(lander.receipted, [sha], "the CI receipt of the landed SHA is still taken")


class AllRunsVerdict(unittest.TestCase):
    def run_(self, i, name, status, conclusion=None):
        return {"databaseId": i, "workflowName": name, "status": status, "conclusion": conclusion}

    def test_verdicts(self):
        v = land.all_runs_verdict
        self.assertEqual(v([])[0], "wait")
        self.assertEqual(v([self.run_(1, "CI", "in_progress")])[0], "wait")
        self.assertEqual(v([self.run_(1, "CI", "completed", "success"), self.run_(2, "Fuzz", "queued")])[0], "wait")
        for bad in ("failure", "cancelled", "skipped", "timed_out", None):
            with self.subTest(bad=bad):
                self.assertEqual(v([self.run_(1, "CI", "completed", bad)])[0], "red")
        self.assertEqual(v([self.run_(1, "CI", "completed", "success"), self.run_(2, "Fuzz", "completed", "success")]),
                         ("ok", "2 workflows"))
        # the newest run of a workflow decides (a re-run after a failure)
        self.assertEqual(v([self.run_(1, "CI", "completed", "failure"), self.run_(5, "CI", "completed", "success")])[0],
                         "ok")
        self.assertEqual(v([self.run_(5, "CI", "completed", "failure"), self.run_(1, "CI", "completed", "success")])[0],
                         "red")


class CiReceipt(unittest.TestCase):
    """Lander.ci_receipt over a stand-in for the runs list"""

    def lander(self, pages):
        class L(land.Lander):
            def __init__(self):  # (no repository: only the polling)
                self.pages = list(pages)
                self.poll_seconds = 0
                self.after_max_polls = 5
                self.written = []
                self.record = []
                self.log = lambda *_: None

            def slug(self):
                return "o/r"

            def list_branch_runs(self, slug, ref):
                return self.pages.pop(0) if len(self.pages) > 1 else self.pages[0]

            def write_ci_receipt(self, sha):
                self.written.append(sha)

            def gh_json(self, *args):
                assert list(args) == ["api", "rate_limit"], args
                return {"resources": {"core": {"remaining": 4999, "limit": 5000, "reset": 0}}}
        return L()

    def r(self, status, conclusion=None, sha="s1", i=1, name="CI"):
        return {"databaseId": i, "workflowName": name, "status": status, "conclusion": conclusion, "headSha": sha}

    def test_waits_for_every_run_then_writes(self):
        lr = self.lander([[self.r("in_progress")], [self.r("completed", "success")]])
        lr.ci_receipt("ci/x", "s1")
        self.assertEqual(lr.written, ["s1"])

    def test_red_stops(self):
        lr = self.lander([[self.r("completed", "failure")]])
        with self.assertRaisesRegex(land.LandError, "red"):
            lr.ci_receipt("ci/x", "s1")
        self.assertEqual(lr.written, [])

    def test_runs_of_another_sha_do_not_count(self):
        lr = self.lander([[self.r("completed", "success", sha="other")]])
        with self.assertRaisesRegex(land.LandError, "in time"):
            lr.ci_receipt("ci/x", "s1")

    def test_running_past_the_polls_stops(self):
        lr = self.lander([[self.r("in_progress")]])
        with self.assertRaisesRegex(land.LandError, "in time"):
            lr.ci_receipt("ci/x", "s1")
        self.assertEqual(lr.written, [])


class Pure(Isolated):
    def test_docs_only(self):
        rules = land.workflow_input_rules(ROOT)
        d = lambda *p: land.docs_only(list(p), rules)  # noqa: E731
        self.assertTrue(d("CHANGELOG.md"))
        self.assertTrue(d("README_JP.md", "docs/ROADMAP.md"))
        # the ledgers land.py rebuilds and checks after every rebase, though workflows read them
        self.assertTrue(d("docs/oracle-status.md", "docs/wiring-status.md", "docs/integration-status.md",
                          "docs/integration-levels.md", "docs/coverage/status.md"))
        self.assertTrue(d("CHANGELOG.md", "docs/oracle-status.md"))
        self.assertFalse(d("CHANGELOG.md", "src/a.rs"))
        self.assertFalse(d("docs/x.md", "src/a.rs"))
        self.assertFalse(d())
        # documents that a workflow reads (from .github/paths): not docs-only
        self.assertFalse(d("docs/PUBLIC_API_SNAPSHOT.txt"))   # security-audit public-api job
        self.assertFalse(d("README.md"))                      # cargo package / wheel metadata
        self.assertFalse(d("docs/wiring-debt.md"))            # wiring_guard
        self.assertFalse(d("CHANGELOG.md", "docs/PUBLIC_API_SNAPSHOT.txt"))
        self.assertFalse(d("docs/x.rs"))                      # **/*.rs: a source file wherever it is
        # outside the document paths
        for p in ("README.md/x", "sub/README.md", "sub/CHANGELOG.md", "Cargo.toml", ".github/paths/x.txt",
                  "scripts/x.py", "tests/a.rs"):
            self.assertFalse(d(p), p)
        # no input list at all: nothing is docs-only (fail-closed)
        with self.assertRaises(land.LandError):
            land.workflow_input_rules(Path(tempfile.mkdtemp()))

    def test_docs_only_follows_the_lists(self):
        import changed_paths as cp
        rules = [cp.compile_patterns(["docs/ROADMAP.md"])]
        self.assertFalse(land.docs_only(["docs/ROADMAP.md"], rules))
        self.assertTrue(land.docs_only(["docs/ROADMAP.md"], []))
        self.assertTrue(land.docs_only(["docs/oracle-status.md"], [cp.compile_patterns(["docs/**"])]))


    def test_direct_reason_rules(self):
        self.assertIsNone(land.direct_reason_problem(False, None))
        self.assertIn("at least 12", land.direct_reason_problem(True, None))
        self.assertIn("at least 12", land.direct_reason_problem(True, "x" * 11))
        self.assertIn("at least 12", land.direct_reason_problem(True, "  " + "x" * 11 + "   "))
        self.assertIsNone(land.direct_reason_problem(True, "x" * 12))
        self.assertIn("only for --direct", land.direct_reason_problem(False, "revert the red main"))

    def test_the_cli_refuses_direct_without_a_reason(self):
        for argv in (["--id", "x", "--direct"], ["--id", "x", "--direct", "--reason", "too short"],
                     ["--id", "x", "--reason", "revert the red main abc"]):
            self.assertEqual(land.main(argv), 2, argv)

    def test_changelog_duplicates(self):
        ok = "# C\n\n## [Unreleased]\n\n### Added\n- a\n- b\n\n## [1.0.0]\n\n### Added\n- a\n"
        self.assertEqual(land.changelog_problems(ok), [])
        self.assertTrue(any("line appears 2" in p for p in land.changelog_problems(ok.replace("- b", "- a"))))
        dup_head = ok.replace("- b\n", "- b\n\n### Added\n- c\n")
        self.assertTrue(any("heading appears 2" in p for p in land.changelog_problems(dup_head)))
        self.assertTrue(land.changelog_problems("# C\n\n## [1.0.0]\n- a\n"))

    def test_blank_integration_empties_only_that_column(self):
        doc = "| Module | Summary | Integration |\n|---|---|---|\n| `a` | sum | step |\n\ntext | x |\n"
        out = land.blank_integration(doc)
        self.assertIn("| `a` | sum | |", out.replace("  ", " "))
        self.assertIn("text | x |", out)
        self.assertIn("| Module | Summary | Integration |", out)

    def test_message_vocabulary(self):
        self.assertEqual(land.message_problems("fix(tgs): keys follow body identity\n\nbody text"), [])
        self.assertTrue(land.message_problems("fix: found by the worker"))


class Identity(Isolated):
    def test_denied_forms(self):
        p = land.identity_problem
        for name, email in (("Some One", "noreply@github.com"), ("Some One", "NoReply@GitHub.com "),
                            ("Some One", "41898282+bot@users.noreply.github.com"),
                            ("Some One", "x@USERS.NOREPLY.GITHUB.COM"),
                            ("web-flow", "a@b.c"), ("Web-Flow", "a@b.c"), ("GitHub", "a@b.c"), (" github ", "a@b.c")):
            self.assertIsNotNone(p(name, email), (name, email))
        for name, email in ((NAME, EMAIL), ("GitHub Actions fan", "a@b.c"), ("Some One", "noreply@github.com.example"),
                            ("Some One", "users.noreply.github.com@example.org"),
                            ("Some One", "a@users.noreply.github.com.example.org"), ("webflow", "a@b.c")):
            self.assertIsNone(p(name, email), (name, email))

    def test_the_override_is_refused(self):
        old = land.IDENTITY
        try:
            for ident in ("Some One <noreply@github.com>", "Some One <9+me@users.noreply.github.com>",
                          "web-flow <a@b.c>", "GitHub <a@b.c>", "GITHUB <a@b.c>", "no email here"):
                land.IDENTITY = ident
                with self.assertRaisesRegex(land.LandError, "LAND_IDENTITY .* (is refused|is not `Name <email>`)"):
                    land.Lander(self.r.work, "T", log=lambda *_: None)
            land.IDENTITY = f"{NAME} <{EMAIL}>"
            land.Lander(self.r.work, "T", log=lambda *_: None)  # the normal identity is accepted
        finally:
            land.IDENTITY = old

    def test_the_cli_refuses_a_denied_override(self):
        old = land.IDENTITY
        try:
            land.IDENTITY = "web-flow <a@b.c>"
            self.assertEqual(land.main(["--id", "x", "--dry-run"]), 2)
        finally:
            land.IDENTITY = old


class Landing(Isolated):

    def test_a_new_source_file_without_lib_tests_stops_the_land(self):
        commit(self.r.work, {"src/c.rs": "pub fn c() {}\n",
                             "CHANGELOG.md": "# Changelog\n\n## [Unreleased]\n\n- start\n- c\n"}, "feat: c")
        lander = self.r.lander()
        with self.assertRaises(land.LandError) as cm:
            lander.land()
        self.assertIn("lib-test gate", str(cm.exception))
        self.assertIn("src/c.rs: new source file without lib tests", str(cm.exception))

    def test_a_src_only_change_takes_the_ci_lane(self):
        commit(self.r.work, {"src/b.rs": "fn b() {}\n", "CHANGELOG.md": "# Changelog\n\n## [Unreleased]\n\n- start\n- b\n"}, "feat: b")
        lander = self.r.lander()
        sha = lander.land()
        self.assertEqual(self.r.origin_head(), sha)
        self.assertIn("wait_evidence ci/T-1", lander.calls)
        self.assertIn("lane: ci (ci/T-1)", lander.record)
        self.assertIn("evidence: ci.yml run 1 success", lander.record)
        self.assertIn(f"landed SHA: {sha} on main (attempt 1)", lander.record)
        self.assertIn(f"evidence SHA: {sha} on ci/T-1", lander.record)   # the evidenced SHA itself landed
        self.assertIn("reason: main-unmoved", lander.record)
        self.assertNotIn("rebase", lander.calls)  # already on main with the fixed committer: not rewritten
        self.assertEqual((self.r.work / "docs/integration-status.md").read_text(), "ledger: a.rs, b.rs\n")
        self.assertIn("docs: regenerate the generated ledgers", git(self.r.work, "log", "-1", "--format=%s"))

    def test_direct_landing_is_recorded_with_its_reason(self):
        commit(self.r.work, {"src/b.rs": "fn b() {}\n", "CHANGELOG.md": "# Changelog\n\n## [Unreleased]\n\n- start\n- b\n"}, "feat: b")
        logged = []
        lander = FakeLander(self.r.work, "T-1", direct_reason="  revert the red main of abc1234  ")
        lander.log = logged.append
        sha = lander.land()
        self.assertEqual(self.r.origin_head(), sha)
        self.assertNotIn("wait_evidence ci/T-1", lander.calls)
        self.assertIn("lane: DIRECT (emergency, no ci/ evidence) reason: revert the red main of abc1234", lander.record)
        self.assertTrue(any("WARNING: DIRECT LANDING" in l for l in logged), logged)
        self.assertTrue(any("WARNING: reason: revert the red main of abc1234" in l for l in logged))
        self.assertTrue(any("landing record:" in l for l in logged))
        self.assertTrue(any("lane: DIRECT" in l for l in logged))
        self.assertIn("evidence SHA: -", lander.record)
        self.assertIn("reason: direct (no evidence)", lander.record)

    def test_direct_landing_without_a_good_reason_is_refused(self):
        for reason in ("", "too short", " " * 20):
            with self.assertRaisesRegex(land.LandError, "at least 12"):
                FakeLander(self.r.work, "T-1", direct_reason=reason)

    def test_ci_lane_waits_for_the_branch_ci(self):
        commit(self.r.work, {"scripts/x.py": "print(1)\n"}, "ci: add x")
        lander = self.r.lander()
        lander.land()
        self.assertIn("wait_evidence ci/T-1", lander.calls)

    def test_the_ci_wait_runs_outside_the_landing_lock(self):
        # another landing can take the lock while this one waits on its CI, so landings
        # whose CI overlaps do not queue behind each other's CI
        commit(self.r.work, {"src/b.rs": "x\n", "CHANGELOG.md": "# Changelog\n\n## [Unreleased]\n\n- start\n- b\n"}, "feat: b")
        taken = []
        lander = self.r.lander()
        plain_wait = lander.wait_evidence

        def wait(ref, sha):
            with self.r.lander(lock_wait=0.2).lock():
                taken.append(ref)
            plain_wait(ref, sha)
        lander.wait_evidence = wait
        sha = lander.land()
        self.assertEqual(self.r.origin_head(), sha)
        self.assertEqual(taken, ["ci/T-1"])

    def test_a_landing_during_the_ci_wait_is_seen_inside_the_lock(self):
        # main gains code while this landing waits outside the lock: the critical section
        # sees the stale base, gathers the evidence again and lands on the new main
        commit(self.r.work, {"src/b.rs": "x\n", "CHANGELOG.md": "# Changelog\n\n## [Unreleased]\n\n- start\n- b\n"}, "feat: b")
        lander = self.r.lander()
        plain_wait = lander.wait_evidence

        def wait(ref, sha):
            if not getattr(lander, "evidenced", None):
                self.r.push_upstream({"src/other.rs": "fn other() {}\n"}, "feat: other")
            plain_wait(ref, sha)
        lander.wait_evidence = wait
        sha = lander.land()
        self.assertEqual(self.r.origin_head(), sha)
        self.assertEqual(lander.calls.count("wait_evidence ci/T-1"), 2)
        self.assertEqual(lander.evidenced[-1], sha)
        subjects = git(self.r.upstream, "log", "--format=%s", "origin/main").splitlines()
        self.assertIn("feat: other", subjects)

    def test_a_red_ci_in_a_round_outside_the_lock_stops_before_main(self):
        commit(self.r.work, {"src/b.rs": "x\n", "CHANGELOG.md": "# Changelog\n\n## [Unreleased]\n\n- start\n- b\n"}, "feat: b")
        lander = self.r.lander()
        plain_wait = lander.wait_evidence

        def wait(ref, sha):
            if not getattr(lander, "evidenced", None):
                self.r.push_upstream({"src/other.rs": "fn other() {}\n"}, "feat: other")
                plain_wait(ref, sha)
                lander.ci_result = "failure"
                return
            plain_wait(ref, sha)
        lander.wait_evidence = wait
        with self.assertRaisesRegex(land.LandError, "ended `failure`"):
            lander.land()
        subjects = git(self.r.upstream, "log", "--format=%s", "origin/main").splitlines()
        self.assertNotIn("feat: b", subjects)
        with self.r.lander(lock_wait=0.2).lock():
            pass   # the failed round left the lock free

    def test_the_last_evidence_round_holds_the_lock_so_the_landing_finishes(self):
        # main gains code during the first two CI waits: the second round runs outside the
        # lock, the last one holds it across its CI wait, and the landing lands
        commit(self.r.work, {"src/b.rs": "x\n", "CHANGELOG.md": "# Changelog\n\n## [Unreleased]\n\n- start\n- b\n"}, "feat: b")
        lander = self.r.lander()
        plain_wait = lander.wait_evidence
        free_during_wait = []

        def wait(ref, sha):
            n = len(getattr(lander, "evidenced", []))
            try:
                with self.r.lander(lock_wait=0.2).lock():
                    free_during_wait.append(True)
            except land.LandError:
                free_during_wait.append(False)
            if n < land.MAX_EVIDENCE - 1:
                self.r.push_upstream({f"src/o{n}.rs": f"fn o{n}() {{}}\n"}, f"feat: o{n}")
            plain_wait(ref, sha)
        lander.wait_evidence = wait
        sha = lander.land()
        self.assertEqual(self.r.origin_head(), sha)
        self.assertEqual(lander.calls.count("wait_evidence ci/T-1"), land.MAX_EVIDENCE)
        self.assertEqual(free_during_wait, [True] * (land.MAX_EVIDENCE - 1) + [False])
        self.assertIn(f"evidence rounds: {land.MAX_EVIDENCE} ({land.MAX_EVIDENCE - 1} with the CI wait outside "
                      "the landing lock, 1 inside)", lander.record)

    def test_red_branch_ci_stops_before_main(self):
        before = self.r.origin_head()
        commit(self.r.work, {"scripts/x.py": "print(1)\n"}, "ci: add x")
        with self.assertRaises(land.LandError):
            self.r.lander(ci_result="failure").land()
        self.assertEqual(self.r.origin_head(), before)

    def test_a_denied_committer_in_the_range_is_refused(self):
        commit(self.r.work, {"docs/x.md": "x\n"}, "docs: x")
        for name, email in (("Some One", "noreply@github.com"), ("Some One", "1234+someone@users.noreply.github.com"),
                            ("web-flow", "a@b.c"), ("GitHub", "a@b.c")):
            commit(self.r.work, {"docs/y.md": name + email + "\n"}, "docs: y")
            git(self.r.work, "-c", f"user.name={name}", "-c", f"user.email={email}", "commit", "-q", "--amend",
                "--no-edit")
            sha = git(self.r.work, "rev-parse", "--short=7", "HEAD")
            with self.assertRaisesRegex(land.LandError, re.escape(f"{sha}: committer `{name} <{email}>` is refused")):
                self.r.lander().land()
            git(self.r.work, "reset", "-q", "--hard", "HEAD~1")

    def test_a_denied_author_is_refused_with_its_field(self):
        commit(self.r.work, {"docs/x.md": "x\n"}, "docs: x", author="GitHub <noreply@github.com>")
        with self.assertRaisesRegex(land.LandError, "author `GitHub <noreply@github.com>` is refused: the email"):
            self.r.lander().land()

    def test_wrong_author_is_refused(self):
        commit(self.r.work, {"src/b.rs": "x\n", "CHANGELOG.md": "# Changelog\n\n## [Unreleased]\n\n- b\n"}, "feat: b",
               author="Someone <someone@host.local>")
        with self.assertRaisesRegex(land.LandError, "author"):
            self.r.lander().land()

    def test_internal_vocabulary_in_a_message_is_refused(self):
        commit(self.r.work, {"src/b.rs": "x\n", "CHANGELOG.md": "# Changelog\n\n## [Unreleased]\n\n- b\n"}, "feat: b (found by a worker)")
        with self.assertRaisesRegex(land.LandError, "worker"):
            self.r.lander().land()

    def test_src_change_needs_a_changelog_line(self):
        commit(self.r.work, {"src/b.rs": "x\n"}, "feat: b")
        with self.assertRaisesRegex(land.LandError, "CHANGELOG"):
            self.r.lander().land()
        self.r.lander(no_changelog=True).land()

    def test_nothing_to_land_fails(self):
        with self.assertRaisesRegex(land.LandError, "nothing to land"):
            self.r.lander().land()

    def test_uncommitted_changes_fail(self):
        commit(self.r.work, {"docs/x.md": "x\n"}, "docs: x")
        write(self.r.work, "docs/y.md", "dirty\n")
        with self.assertRaisesRegex(land.LandError, "uncommitted"):
            self.r.lander().land()

    def test_ledger_conflict_takes_main_and_regenerates(self):
        commit(self.r.work, {"src/b.rs": "x\n", "CHANGELOG.md": "# Changelog\n\n## [Unreleased]\n\n- start\n- b\n",
                             "docs/integration-status.md": "ledger: mine\n"}, "feat: b")
        self.r.push_upstream({"docs/integration-status.md": "ledger: bot\n"}, "docs: update integration status")
        sha = self.r.lander().land()
        self.assertEqual(self.r.origin_head(), sha)
        self.assertEqual((self.r.work / "docs/integration-status.md").read_text(), "ledger: a.rs, b.rs\n")

    def test_public_api_snapshot_conflict_is_regenerated(self):
        commit(self.r.work, {"src/b.rs": "x\n", "CHANGELOG.md": "# Changelog\n\n## [Unreleased]\n\n- start\n- b\n",
                             "docs/PUBLIC_API_SNAPSHOT.txt": "pub fn b\n"}, "feat: b")
        self.r.push_upstream({"docs/PUBLIC_API_SNAPSHOT.txt": "pub fn c\n"}, "feat: c api")
        sha = self.r.lander().land()
        self.assertEqual(self.r.origin_head(), sha)

    HASH_BODY = ("feat: b with a cfg path\n\n"
                 "#[path = \"../tests/b_oracle.rs\"] brings the oracle into the lib tests\n"
                 "# a line that starts with a hash\n"
                 "  #indented hash\n\n"
                 "trailing text\n")

    def commit_with_hash_lines(self) -> str:
        write(self.r.work, "src/b.rs", "x\n")
        write(self.r.work, "CHANGELOG.md", "# Changelog\n\n## [Unreleased]\n\n- start\n- mine\n")
        git(self.r.work, "add", "-A")
        msg = self.r.dir / "msg.txt"
        msg.write_text(self.HASH_BODY, encoding="utf-8")
        subprocess.run(["git", *ID, "commit", "-q", "--cleanup=verbatim", "-F", str(msg), "--author", f"{NAME} <{EMAIL}>",
                        "--date", "2001-02-03T04:05:06+00:00"], cwd=self.r.work, check=True)
        return git(self.r.work, "rev-parse", "HEAD")

    def raw(self, repo: Path, rev: str) -> bytes:
        out = subprocess.run(["git", "cat-file", "commit", rev], cwd=repo, capture_output=True, check=True).stdout
        return out.partition(b"\n\n")[2]

    def test_a_hash_line_survives_a_conflicted_rebase(self):
        mine = self.commit_with_hash_lines()
        before = self.raw(self.r.work, mine)
        self.assertIn(b"#[path", before)
        self.r.push_upstream({"CHANGELOG.md": "# Changelog\n\n## [Unreleased]\n\n- start\n- theirs\n"},
                             "docs(changelog): theirs")
        class Reflog(FakeLander):
            # the reflog of land.py's own working copy, read before it is removed
            def _land(self):
                sha = super()._land()
                self.reflog = git(self.root, "reflog", "--format=%gs").splitlines()
                return sha
        lander = Reflog(self.r.work, "T-1")
        sha = lander.land()
        # the pick stopped on the conflict and was committed by land.py itself (between the
        # rebase's start and finish), not by `rebase --continue`
        # (a detached HEAD: the rebase ends without a `finish` entry; a pick finished by
        # `rebase --continue` would show as `rebase (continue): ...`)
        log = lander.reflog
        start = log.index("rebase (start): checkout origin/main")
        self.assertIn("commit: feat: b with a cfg path", log[:start], log)
        self.assertFalse([l for l in log if l.startswith("rebase (continue)")], log)
        git(self.r.upstream, "fetch", "-q")
        landed = git(self.r.upstream, "rev-list", "--reverse", "origin/main~2..origin/main").split()
        ours = [c for c in landed if git(self.r.upstream, "log", "-1", "--format=%s", c) == "feat: b with a cfg path"]
        self.assertEqual(len(ours), 1, landed)
        self.assertEqual(self.raw(self.r.upstream, ours[0]), before)   # byte-identical, '#' lines kept
        who = git(self.r.upstream, "log", "-1", "--format=%an <%ae>|%at|%cn <%ce>", ours[0])
        self.assertEqual(who, f"{NAME} <{EMAIL}>|981173106|{NAME} <{EMAIL}>")   # 2001-02-03T04:05:06Z
        self.assertEqual(self.r.origin_head(), sha)
        text = (self.r.work / "CHANGELOG.md").read_text()
        self.assertIn("- mine", text)
        self.assertIn("- theirs", text)

    def test_a_changed_message_is_refused_before_the_push(self):
        mine = self.commit_with_hash_lines()
        before_head = self.r.origin_head()

        class Rewriting(FakeLander):
            # stands for any step that would change a message (what the default cleanup did)
            def regenerate(self):
                super().regenerate()
                if not getattr(self, "rewritten", False):
                    self.rewritten = True
                    msg = Path(tempfile.mkdtemp()) / "stripped.txt"   # (the working copy's .git is a file)
                    msg.write_text("feat: b with a cfg path\n\ntrailing text\n", encoding="utf-8")
                    subprocess.run(["git", *ID, "commit", "-q", "--amend", "-F", str(msg)], cwd=self.root, check=True)
        for kw in ({}, {"direct_reason": "revert the red main of abc1234"}):   # the ci/ lane and --direct
            lander = Rewriting(self.r.work, "T-1", **kw)
            with self.assertRaisesRegex(land.LandError, "commit message of [0-9a-f]{7} \\(was [0-9a-f]{7}\\) differs from "
                                                        "before the rebase; first difference: "):
                lander.land()
            self.assertEqual(self.r.origin_head(), before_head, f"nothing was pushed ({kw})")
            self.assertNotIn("wait_evidence ci/T-1", lander.calls)
            git(self.r.work, "reset", "-q", "--hard", mine)

    def test_the_message_invariant(self):
        mine = self.commit_with_hash_lines()
        lander = self.r.lander()
        lander.fetch()
        with self.assertRaisesRegex(land.LandError, "compared nothing"):
            lander.check_messages()               # nothing recorded before the rebase
        lander.original_messages = lander.our_messages()
        lander.check_messages()                   # unchanged: passes
        # land.py's own ledger commit is not one of ours and does not count
        write(self.r.work, "docs/integration-status.md", "ledger: changed\n")
        git(self.r.work, "commit", "-qam", land.REGEN_MESSAGE)
        lander.check_messages()
        # any other change: the first differing line is named
        lander.original_messages = [(s, m.replace(b"# a line", b"# A line")) for s, m in lander.original_messages]
        with self.assertRaisesRegex(land.LandError, r"first difference: '- # A line"):
            lander.check_messages()
        lander.original_messages = lander.original_messages * 2
        with self.assertRaisesRegex(land.LandError, "2 commits before the rebase, 1 now"):
            lander.check_messages()

    def test_changelog_lines_from_both_sides_merge(self):
        commit(self.r.work, {"src/b.rs": "x\n", "CHANGELOG.md": "# Changelog\n\n## [Unreleased]\n\n- start\n- mine\n"}, "feat: b")
        self.r.push_upstream({"CHANGELOG.md": "# Changelog\n\n## [Unreleased]\n\n- start\n- theirs\n"}, "docs(changelog): theirs")
        self.r.lander().land()
        text = (self.r.work / "CHANGELOG.md").read_text()
        self.assertIn("- mine", text)
        self.assertIn("- theirs", text)

    def test_changelog_conflict_merges_without_gitattributes(self):
        self.r.close()
        self.r = Repo(gitattributes=False)
        commit(self.r.work, {"src/b.rs": "x\n", "CHANGELOG.md": "# Changelog\n\n## [Unreleased]\n\n- start\n- mine\n"},
               "feat: b")
        self.r.push_upstream({"CHANGELOG.md": "# Changelog\n\n## [Unreleased]\n\n- start\n- theirs\n"},
                             "docs(changelog): theirs")
        sha = self.r.lander().land()
        self.assertEqual(self.r.origin_head(), sha)
        text = (self.r.work / "CHANGELOG.md").read_text()
        self.assertIn("- mine", text)
        self.assertIn("- theirs", text)
        self.assertNotIn("<<<<<<<", text)

    def test_source_conflict_stops_and_leaves_no_rebase(self):
        commit(self.r.work, {"src/a.rs": "fn a() { mine }\n", "CHANGELOG.md": "# Changelog\n\n## [Unreleased]\n\n- a\n"}, "fix: a")
        self.r.push_upstream({"src/a.rs": "fn a() { theirs }\n"}, "fix: a upstream")
        upstream_head = self.r.origin_head()
        mine = git(self.r.work, "rev-parse", "HEAD")
        with self.assertRaisesRegex(land.LandError, "outside the generated ledgers"):
            self.r.lander().land()
        self.assertEqual(self.r.origin_head(), upstream_head, "nothing of ours reached main")
        self.assertFalse((self.r.work / ".git" / "rebase-merge").exists(), "the rebase was aborted")
        self.assertEqual(git(self.r.work, "rev-parse", "HEAD"), mine, "our commit is left as it was")

    def test_the_ledgers_are_regenerated_before_the_first_preflight(self):
        # preflight checks the ledgers against a freshly built index; a branch
        # whose ledgers were written from an older index must not fail there
        commit(self.r.work, {"src/b.rs": "x\n", "CHANGELOG.md": "# Changelog\n\n## [Unreleased]\n\n- start\n- b\n"}, "feat: b")
        lander = self.r.lander()
        lander.land()
        self.assertLess(lander.calls.index("regenerate"), lander.calls.index("preflight"), lander.calls)
        landed = git(self.r.work, "show", "HEAD:docs/integration-status.md")
        self.assertIn("b.rs", landed)

    def test_docs_only_upstream_reruns_preflight_on_the_rebased_tree(self):
        # (2026-10-29: was "does not rerun". Every tree land.py pushes needs the receipt of a preflight run on it,
        # which the pre-push gate asks for: the documents-only rebase makes a new tree, so the preflight runs again)
        commit(self.r.work, {"src/b.rs": "x\n", "CHANGELOG.md": "# Changelog\n\n## [Unreleased]\n\n- start\n- b\n"}, "feat: b")
        lander = self.r.lander(before_push=lambda: self.r.push_upstream({"docs/oracle-status.md": "regenerated\n"},
                                                                         "docs: oracle-status"))
        sha = lander.land()
        self.assertEqual(lander.preflight_runs, 2)
        self.assertEqual(lander.calls.count("wait_evidence ci/T-1"), 1)
        self.assertNotIn("compile", lander.calls)
        self.assertIn("reason: docs-only-moved", lander.record)
        self.assertIn(f"evidence SHA: {lander.evidenced[0]} on ci/T-1", lander.record)
        self.assertIn(f"landed SHA: {sha} on main (attempt 1)", lander.record)
        self.assertNotEqual(lander.evidenced[0], sha)  # rebased onto the documents

    # --- what reaches main is the evidence: land.py's own working copy, the evidence rule ----

    def landing_logs(self, lander) -> list[str]:
        logged = []
        lander.log = logged.append
        return logged

    def test_the_last_line_names_evidence_landed_and_rule(self):
        commit(self.r.work, {"src/b.rs": "fn b() {}\n", "CHANGELOG.md": "# Changelog\n\n## [Unreleased]\n\n- start\n- b\n"}, "feat: b")
        source = git(self.r.work, "rev-parse", "HEAD")
        lander = self.r.lander()
        logged = self.landing_logs(lander)
        sha = lander.land()
        self.assertEqual(logged[-1], f"EVIDENCE {sha} LANDED {sha} RULE main-unmoved")
        self.assertIn(f"source SHA: {source} (the checkout's HEAD at the start)", lander.record)
        self.assertEqual(git(self.r.work, "rev-parse", "HEAD"), sha)   # the checkout follows the landing
        self.assertEqual(git(self.r.work, "worktree", "list", "--porcelain").count("worktree "), 1)  # removed
        # docs-only-moved and direct name their rule too
        commit(self.r.work, {"src/c.rs": "fn c() {}\n", "CHANGELOG.md": "# Changelog\n\n## [Unreleased]\n\n- start\n- b\n- c\n",
                             "scripts/lib-test-exempt.txt": "src/b.rs fixture for the landing steps\nsrc/c.rs fixture\n"},
               "feat: c")
        lander = self.r.lander(before_push=lambda: self.r.push_upstream({"docs/oracle-status.md": "regenerated\n"},
                                                                         "docs: oracle-status"))
        logged = self.landing_logs(lander)
        sha = lander.land()
        self.assertEqual(logged[-1], f"EVIDENCE {lander.evidenced[0]} LANDED {sha} RULE docs-only-moved")
        commit(self.r.work, {"docs/d.md": "d\n"}, "docs: d")
        lander = FakeLander(self.r.work, "T-1", direct_reason="revert the red main of abc1234")
        logged = self.landing_logs(lander)
        sha = lander.land()
        self.assertEqual(logged[-1], f"EVIDENCE - LANDED {sha} RULE direct")

    def test_a_checkout_moved_during_the_wait_is_refused(self):
        # what happened once: during the CI wait the operator checked out another branch (a child of
        # the evidence) in the same checkout, and the push of HEAD took that commit to main
        commit(self.r.work, {"src/b.rs": "fn b() {}\n", "CHANGELOG.md": "# Changelog\n\n## [Unreleased]\n\n- start\n- b\n"}, "feat: b")
        before = self.r.origin_head()
        work = self.r.work

        class Meddled(FakeLander):
            def wait_evidence(self, ref, sha):
                super().wait_evidence(ref, sha)
                git(work, "checkout", "-q", "-b", "next")
                commit(work, {"docs/next.md": "unverified\n"}, "docs: next")
        lander = Meddled(work, "T-1")
        with self.assertRaisesRegex(land.LandError, "the checkout's HEAD moved during the landing"):
            lander.land()
        self.assertEqual(self.r.origin_head(), before)

    def test_a_working_copy_moved_after_the_preparation_is_refused(self):
        commit(self.r.work, {"src/b.rs": "fn b() {}\n", "CHANGELOG.md": "# Changelog\n\n## [Unreleased]\n\n- start\n- b\n"}, "feat: b")
        before = self.r.origin_head()

        class Moved(FakeLander):
            # a step between the preparation and the push that moves land.py's own HEAD
            def check_remote(self):
                super().check_remote()
                if "wait_evidence ci/T-1" in self.calls and not getattr(self, "moved", False):
                    self.moved = True
                    git(self.root, *ID, "commit", "-q", "--allow-empty", "-m", "docs: extra")
        with self.assertRaisesRegex(land.LandError, "land.py's working copy moved from the prepared [0-9a-f]{7}"):
            Moved(self.r.work, "T-1").land()
        self.assertEqual(self.r.origin_head(), before)

    def test_a_checkout_with_changes_is_not_overwritten_after_the_landing(self):
        # changes made in the checkout during the landing, in a file the landing changes: the
        # landing stands, `reset --keep` refuses and leaves the checkout and the change as they were
        commit(self.r.work, {"src/b.rs": "fn b() {}\n", "CHANGELOG.md": "# Changelog\n\n## [Unreleased]\n\n- start\n- b\n"}, "feat: b")
        source = git(self.r.work, "rev-parse", "HEAD")
        work = self.r.work

        class Edited(FakeLander):
            def wait_evidence(self, ref, sha):
                super().wait_evidence(ref, sha)
                write(work, "docs/integration-status.md", "edited by hand\n")
        lander = Edited(work, "T-1")
        logged = self.landing_logs(lander)
        sha = lander.land()
        self.assertEqual(self.r.origin_head(), sha)
        self.assertNotEqual(sha, source)   # the ledger commit: the file differs between the two
        self.assertEqual(git(work, "rev-parse", "HEAD"), source)
        self.assertEqual((work / "docs/integration-status.md").read_text(), "edited by hand\n")
        self.assertTrue(lander.checkout_lagging)
        self.assertTrue(any(l.startswith(f"landed {sha[:7]}, but the checkout stays at {source[:7]}") for l in logged), logged)
        self.assertEqual(land.landing_exit(0, lander), land.EXIT_CHECKOUT)
        self.assertEqual(land.landing_exit(land.EXIT_RED, lander), land.EXIT_RED)   # a red main comes first
        self.assertEqual(land.landing_exit(0, self.r.lander()), 0)

    def test_an_evidence_branch_moved_after_the_evidence_is_refused(self):
        commit(self.r.work, {"src/b.rs": "fn b() {}\n", "CHANGELOG.md": "# Changelog\n\n## [Unreleased]\n\n- start\n- b\n"}, "feat: b")
        before = self.r.origin_head()
        upstream = self.r.upstream

        class Moved(FakeLander):
            def wait_evidence(self, ref, sha):
                super().wait_evidence(ref, sha)
                git(upstream, "push", "-q", "--force", "origin", f"{before}:refs/heads/{ref}")
        with self.assertRaisesRegex(land.LandError, "ci/T-1 is [0-9a-f]{7}, not the evidence [0-9a-f]{7}"):
            Moved(self.r.work, "T-1").land()
        self.assertEqual(self.r.origin_head(), before)

    def test_docs_only_moved_with_a_change_beyond_the_evidence_is_refused(self):
        commit(self.r.work, {"src/b.rs": "x\n", "CHANGELOG.md": "# Changelog\n\n## [Unreleased]\n\n- start\n- b\n"}, "feat: b")
        before = self.r.origin_head()

        class Extra(FakeLander):
            # a step after the evidence that slips in a change of its own (a source file in an
            # existing commit: the commit count and the messages stay as they were)
            def prepare(self, verify):
                sha = super().prepare(verify)
                if self.calls.count("checks") >= 2:
                    write(self.root, "src/z.rs", "fn z() {}\n")
                    git(self.root, "add", "src/z.rs")
                    git(self.root, *ID, "commit", "-q", "--amend", "--no-edit")
                    sha = git(self.root, "rev-parse", "HEAD")
                return sha
        lander = Extra(self.r.work, "T-1")
        lander.moves = [lambda: self.r.push_upstream({"docs/oracle-status.md": "regenerated\n"}, "docs: oracle-status")]
        with self.assertRaisesRegex(land.LandError, "differs from the evidence [0-9a-f]{7} outside the paths main "
                                                    "gained and the ledgers: \\['src/z.rs'\\]"):
            lander.land()
        self.assertEqual(self.r.origin_head(), git(self.r.upstream, "rev-parse", "HEAD"))   # only main's own doc
        self.assertNotEqual(self.r.origin_head(), before)

    def test_docs_only_moved_with_the_patches_moved_between_commits_is_refused(self):
        # the same tree, the same commits and messages, but the change of one commit moved into
        # another: only the patch comparison sees it
        commit(self.r.work, {"src/b.rs": "x\n", "CHANGELOG.md": "# Changelog\n\n## [Unreleased]\n\n- start\n- b\n"}, "feat: b")
        commit(self.r.work, {"src/b.rs": "y\n", "docs/c.md": "c\n"}, "feat: b then c")

        class Shuffled(FakeLander):
            def prepare(self, verify):
                sha = super().prepare(verify)
                if self.calls.count("checks") >= 2:
                    base = git(self.root, "merge-base", "HEAD", self.upstream())
                    ours = git(self.root, "rev-list", "--reverse", f"{base}..HEAD").split()
                    git(self.root, "checkout", "-q", "--detach", base)
                    write(self.root, "src/b.rs", "y\n")
                    write(self.root, "CHANGELOG.md", git(self.root, "show", f"{ours[0]}:CHANGELOG.md") + "\n")
                    git(self.root, "add", "-A")
                    git(self.root, *ID, "commit", "-q", "-C", ours[0])
                    write(self.root, "docs/c.md", "c\n")
                    git(self.root, "add", "-A")
                    git(self.root, *ID, "commit", "-q", "-C", ours[1])
                    for c in ours[2:]:
                        git(self.root, *ID, "cherry-pick", "--allow-empty", c)
                    self.assertEqual(git(self.root, "rev-parse", "HEAD^{tree}"), git(self.root, "rev-parse", f"{sha}^{{tree}}"))
                    sha = git(self.root, "rev-parse", "HEAD")
                return sha
            assertEqual = unittest.TestCase().assertEqual
        lander = Shuffled(self.r.work, "T-1")
        lander.moves = [lambda: self.r.push_upstream({"docs/oracle-status.md": "regenerated\n"}, "docs: oracle-status")]
        with self.assertRaisesRegex(land.LandError, "does not carry the patches of the evidence [0-9a-f]{7} \\(2 commits vs 2\\)"):
            lander.land()

    def changelog_on_both_sides(self, ours: str = "- b\n") -> None:
        """our commit adds `ours` to CHANGELOG.md; main adds `- u` to the same list after the evidence"""
        commit(self.r.work, {"src/b.rs": "x\n", "CHANGELOG.md": "# Changelog\n\n## [Unreleased]\n\n- start\n" + ours}, "feat: b")
        self.r.moved = lambda: self.r.push_upstream({"CHANGELOG.md": "# Changelog\n\n## [Unreleased]\n\n- start\n- u\n"},
                                                    "docs: changelog")

    def resolving(self, path: str, drop: list[str], replace: dict[str, str] | None = None,
                  restore: str | None = None) -> "FakeLander":
        """a landing whose rebase resolution leaves out the lines `drop` from `path` (one occurrence each),
        replaces whole lines by `replace`, or (`restore`) writes `path` back with that content"""
        class Resolved(FakeLander):
            def prepare(self, verify):
                sha = super().prepare(verify)
                if self.calls.count("checks") >= 2:
                    if restore is not None:
                        text = restore
                    else:
                        text = self.git("cat-file", "blob", self.git("rev-parse", "HEAD:./" + path)) + "\n"
                    for line in drop:
                        text = text.replace(line + "\n", "", 1)
                    for line, by in (replace or {}).items():
                        text = text.replace(line + "\n", by + "\n", 1)
                    write(self.root, path, text)
                    git(self.root, "add", "--", "./" + path)
                    git(self.root, *ID, "commit", "-q", "--amend", "--no-edit")
                    sha = git(self.root, "rev-parse", "HEAD")
                return sha
        lander = Resolved(self.r.work, "T-1")
        lander.moves = [self.r.moved]
        return lander

    def refused_with(self, lander, detail: str) -> None:
        with self.assertRaisesRegex(land.LandError, "drops lines in a path main changed after the evidence [0-9a-f]{7}: "
                                                    + detail + "$"):
            lander.land()
        self.assertEqual(self.r.origin_head(), git(self.r.upstream, "rev-parse", "HEAD"))   # only main's own doc

    def test_docs_only_moved_keeps_the_lines_of_both_sides_in_a_path_main_gained(self):
        self.changelog_on_both_sides()
        lander = self.r.lander()
        lander.moves = [self.r.moved]
        logged = self.landing_logs(lander)
        sha = lander.land()
        self.assertIn("reason: docs-only-moved", lander.record)
        self.assertIn("docs-only-moved: 2 lines main or the evidence added in 1 path(s) main changed are kept", logged)
        text = git(self.r.origin, "show", f"{sha}:CHANGELOG.md")
        self.assertIn("- b", text)
        self.assertIn("- u", text)

    def test_docs_only_moved_that_drops_our_line_is_refused(self):
        # the patch comparison leaves out the paths main gained: only the counted lines see it
        self.changelog_on_both_sides()
        self.refused_with(self.resolving("CHANGELOG.md", ["- b"]),
                          "CHANGELOG.md \\(main: 0 of 1 lines, ours: 1 of 1 lines\\)")

    def test_docs_only_moved_that_drops_mains_line_is_refused(self):
        # the other side: a resolution that keeps ours and drops main's line would revert main's change
        self.changelog_on_both_sides()
        self.refused_with(self.resolving("CHANGELOG.md", ["- u"]),
                          "CHANGELOG.md \\(main: 1 of 1 lines, ours: 0 of 1 lines\\)")

    def test_docs_only_moved_that_drops_both_sides_is_refused(self):
        self.changelog_on_both_sides()
        self.refused_with(self.resolving("CHANGELOG.md", ["- b", "- u"]),
                          "CHANGELOG.md \\(main: 1 of 1 lines, ours: 1 of 1 lines\\)")

    def test_docs_only_moved_counts_a_line_added_twice(self):
        # two copies added, one kept: a set comparison would pass this
        self.doc_on_both_sides("docs/notes.md", ours="- ours\n- ours\n")
        self.refused_with(self.resolving("docs/notes.md", ["- ours"]),
                          "docs/notes.md \\(main: 0 of 1 lines, ours: 1 of 2 lines\\)")

    def doc_on_both_sides(self, old: str, new: str | None = None, ours: str = "- ours\n") -> None:
        """`old` exists before the evidence; ours appends `ours` at its end; main inserts `- main` at its
        start (renaming it to `new`): the two edits do not overlap, so the rebase has no conflict"""
        self.r.push_upstream({old: "doc\none\ntwo\nthree\n"}, "docs: start")
        git(self.r.work, "pull", "-q", "--rebase", "origin", "main")
        commit(self.r.work, {"src/b.rs": "x\n", old: "doc\none\ntwo\nthree\n" + ours,
                             "CHANGELOG.md": "# Changelog\n\n## [Unreleased]\n\n- start\n- b\n"}, "feat: b")
        upstream = self.r.upstream

        def moved():
            git(upstream, "pull", "-q", "--rebase", "origin", "main")
            target = new or old
            if new:
                git(upstream, "mv", old, new)
            write(upstream, target, "- main\ndoc\none\ntwo\nthree\n")
            git(upstream, "add", "-A")
            git(upstream, *ID, "commit", "-q", "-m", "docs: move")
            git(upstream, "push", "-q", "origin", "main")
        self.r.moved = moved

    def test_docs_only_moved_follows_a_document_main_renamed(self):
        self.doc_on_both_sides("docs/guide.md", "docs/guide-2.md")
        lander = self.r.lander()
        lander.moves = [self.r.moved]
        logged = self.landing_logs(lander)
        sha = lander.land()
        self.assertIn("reason: docs-only-moved", lander.record)
        text = git(self.r.origin, "show", f"{sha}:docs/guide-2.md")
        self.assertIn("- ours", text)
        self.assertIn("- main", text)
        self.assertTrue(any(l.startswith("docs-only-moved: 2 lines") for l in logged), logged)

    def test_docs_only_moved_in_a_renamed_document_that_drops_our_line_is_refused(self):
        self.doc_on_both_sides("docs/guide.md", "docs/guide-2.md")
        self.refused_with(self.resolving("docs/guide-2.md", ["- ours"]),
                          "docs/guide-2.md \\(main: 0 of 1 lines, ours: 1 of 1 lines\\)")

    def test_docs_only_moved_reads_a_path_with_a_space_and_non_ascii_characters(self):
        # git quotes such a path in its text output; the NUL-separated reading names it as it is
        self.doc_on_both_sides("docs/ノート 1.md")
        self.refused_with(self.resolving("docs/ノート 1.md", ["- main"]),
                          "docs/ノート 1.md \\(main: 1 of 1 lines, ours: 0 of 1 lines\\)")

    def test_kept_lines_reads_a_path_that_looks_like_pathspec_magic(self):
        # `:x.md` given to git as a pathspec is magic and matches nothing, so every side would read
        # empty; a root file is not a document, so this is checked on the function, not via land()
        # (the commits are made with plumbing: a `:` in a file name cannot be written on Windows)
        root = self.r.work

        def tree_commit(text: str, parent: str, msg: str) -> str:
            # bytes on stdin: in text mode Windows would turn each \n into \r\n
            blob = subprocess.run(["git", "hash-object", "-w", "--stdin"], cwd=root, input=text.encode(),
                                  capture_output=True, check=True).stdout.decode().strip()
            tree = subprocess.run(["git", "mktree", "-z"], cwd=root, input=f"100644 blob {blob}\t:x.md\0".encode(),
                                  capture_output=True, check=True).stdout.decode().strip()
            return git(root, "commit-tree", tree, "-p", parent, "-m", msg)
        start = git(root, "rev-parse", "HEAD")
        base = tree_commit("doc\none\n", start, "docs: start")
        evidence = tree_commit("doc\none\n- ours\n", base, "docs: ours")
        main = tree_commit("- main\ndoc\none\n", base, "docs: main")
        landed = tree_commit("- main\ndoc\none\n", main, "docs: ours, resolved without our line")
        lander = self.r.lander()
        with self.assertRaisesRegex(land.LandError, ":x.md \\(main: 0 of 1 lines, ours: 1 of 1 lines\\)$"):
            lander.check_kept_lines(evidence, base, main, landed, set())

    def test_docs_only_moved_with_a_document_main_renamed_into_a_ledger_is_refused(self):
        # a ledger is regenerated, so our line in the renamed file would be lost without a dropped line
        self.doc_on_both_sides("docs/notes.md", "docs/oracle-status.md")
        lander = self.r.lander()
        lander.moves = [self.r.moved]
        with self.assertRaisesRegex(land.LandError, "main renamed docs/notes.md into the ledger "
                                                    "docs/oracle-status.md, which is regenerated"):
            lander.land()
        self.assertEqual(self.r.origin_head(), git(self.r.upstream, "rev-parse", "HEAD"))

    def test_docs_only_moved_that_brings_back_a_document_main_deleted_is_refused(self):
        self.r.push_upstream({"docs/old.md": "old\n"}, "docs: old")
        git(self.r.work, "pull", "-q", "--rebase", "origin", "main")
        commit(self.r.work, {"src/b.rs": "x\n", "CHANGELOG.md": "# Changelog\n\n## [Unreleased]\n\n- start\n- b\n"}, "feat: b")
        upstream = self.r.upstream

        def moved():
            git(upstream, "pull", "-q", "--rebase", "origin", "main")
            git(upstream, "rm", "-q", "docs/old.md")
            git(upstream, *ID, "commit", "-q", "-m", "docs: drop old")
            git(upstream, "push", "-q", "origin", "main")
        self.r.moved = moved
        with self.assertRaisesRegex(land.LandError, "main deleted docs/old.md, the landed tree has it again"):
            self.resolving("docs/old.md", [], restore="old\n").land()
        self.assertEqual(self.r.origin_head(), git(self.r.upstream, "rev-parse", "HEAD"))

    def test_docs_only_moved_that_brings_back_the_old_name_of_a_renamed_document_is_refused(self):
        self.doc_on_both_sides("docs/notes.md", "docs/notes-2.md", ours="")
        with self.assertRaisesRegex(land.LandError, "main renamed docs/notes.md to docs/notes-2.md, "
                                                    "the landed tree has docs/notes.md again"):
            self.resolving("docs/notes.md", [], restore="doc\n").land()
        self.assertEqual(self.r.origin_head(), git(self.r.upstream, "rev-parse", "HEAD"))

    def test_docs_only_moved_splits_lines_at_newline_only(self):
        # str.splitlines() also splits at a form feed: "a<FF>b" would match a landed "b" and "a"
        self.doc_on_both_sides("docs/notes.md", ours="a\x0cb\n")
        self.refused_with(self.resolving("docs/notes.md", [], replace={"a\x0cb": "b\na"}),
                          "docs/notes.md \\(main: 0 of 1 lines, ours: 1 of 1 lines\\)")

    def test_docs_only_moved_with_only_ledgers_gained_compares_none(self):
        commit(self.r.work, {"src/b.rs": "x\n", "CHANGELOG.md": "# Changelog\n\n## [Unreleased]\n\n- start\n- b\n"}, "feat: b")
        lander = self.r.lander()
        lander.moves = [lambda: self.r.push_upstream({"docs/oracle-status.md": "regenerated\n"}, "docs: oracle-status")]
        logged = self.landing_logs(lander)
        lander.land()
        self.assertIn("reason: docs-only-moved", lander.record)
        self.assertIn("docs-only-moved: main changed no path outside the ledgers (0 compared)", logged)

    def test_code_upstream_in_other_files_reruns_preflight_on_the_rebased_tree(self):
        # (2026-10-29: was "compiles but does not rerun". The rebased tree needs its own receipt, so the preflight,
        # which covers the compile check, runs in place of it)
        commit(self.r.work, {"src/b.rs": "x\n", "CHANGELOG.md": "# Changelog\n\n## [Unreleased]\n\n- start\n- b\n"}, "feat: b")
        lander = self.r.lander(before_push=lambda: self.r.push_upstream({"src/c.rs": "fn c() {}\n"}, "feat: c"))
        sha = lander.land()
        self.assertEqual(lander.preflight_runs, 2)
        self.assertNotIn("compile", lander.calls)
        self.assertEqual(lander.calls.count("wait_evidence ci/T-1"), 2)
        self.assertEqual(lander.evidenced[-1], sha)
        self.assertIn("reason: re-evidenced (evidence rounds 2)", lander.record)
        self.assertEqual([l for l in lander.record if l.startswith("evidence: ")],
                         ["evidence: ci.yml run 1 success"])  # only the runs of the last evidence SHA

    def test_upstream_touching_our_file_reruns_preflight(self):
        write(self.r.work, "src/b.rs", "fn b1() {}\n\n\n\n\nfn b2() {}\n")
        git(self.r.work, "add", "-A")
        git(self.r.work, "commit", "-q", "--author", f"{NAME} <{EMAIL}>", "-m", "feat: b base")
        git(self.r.work, "push", "-q", "origin", "HEAD:main")
        commit(self.r.work, {"src/b.rs": "fn b1() { mine }\n\n\n\n\nfn b2() {}\n",
                             "CHANGELOG.md": "# Changelog\n\n## [Unreleased]\n\n- start\n- b\n"}, "feat: b1")
        lander = self.r.lander(before_push=lambda: self.r.push_upstream(
            {"src/b.rs": "fn b1() {}\n\n\n\n\nfn b2() { theirs }\n"}, "feat: b2"))
        lander.land()
        self.assertEqual(lander.preflight_runs, 2)
        self.assertNotIn("compile", lander.calls)
        self.assertEqual(lander.calls.count("wait_evidence ci/T-1"), 2)

    def test_upstream_changing_the_build_reruns_preflight(self):
        commit(self.r.work, {"src/b.rs": "x\n", "CHANGELOG.md": "# Changelog\n\n## [Unreleased]\n\n- start\n- b\n"}, "feat: b")
        lander = self.r.lander(before_push=lambda: self.r.push_upstream({"Cargo.toml": "[package]\nname = \"x\"\n"},
                                                                         "build: deps"))
        lander.land()
        self.assertEqual(lander.preflight_runs, 2)
        self.assertEqual(lander.calls.count("wait_evidence ci/T-1"), 2)

    def test_a_snapshot_move_is_code_and_is_evidenced_again(self):
        commit(self.r.work, {"src/b.rs": "x\n", "CHANGELOG.md": "# Changelog\n\n## [Unreleased]\n\n- start\n- b\n"}, "feat: b")
        lander = self.r.lander(before_push=lambda: self.r.push_upstream({"docs/PUBLIC_API_SNAPSHOT.txt": "pub fn z\n"},
                                                                         "docs: snapshot"))
        lander.land()
        self.assertEqual(lander.calls.count("wait_evidence ci/T-1"), 2)
        self.assertIn("reason: re-evidenced (evidence rounds 2)", lander.record)

    def test_a_changelog_and_source_move_is_code(self):
        commit(self.r.work, {"src/b.rs": "x\n", "CHANGELOG.md": "# Changelog\n\n## [Unreleased]\n\n- start\n- b\n"}, "feat: b")
        lander = self.r.lander(before_push=lambda: self.r.push_upstream(
            {"CHANGELOG.md": "# Changelog\n\n## [Unreleased]\n\n- start\n- c\n", "src/c.rs": "fn c() {}\n"}, "feat: c"))
        lander.land()
        self.assertEqual(lander.calls.count("wait_evidence ci/T-1"), 2)

    def test_main_moving_by_code_three_times_stops(self):
        # the last round holds the landing lock, so only a push that does not take it (a
        # push outside land.py) can still move main under it: then the landing stops
        commit(self.r.work, {"src/b.rs": "x\n", "CHANGELOG.md": "# Changelog\n\n## [Unreleased]\n\n- start\n- b\n"}, "feat: b")
        lander = self.r.lander()
        plain_wait = lander.wait_evidence

        def wait(ref, sha):
            n = len(getattr(lander, "evidenced", []))
            self.r.push_upstream({f"src/m{n + 1}.rs": f"fn m{n + 1}() {{}}\n"}, f"feat: m{n + 1}")
            plain_wait(ref, sha)
        lander.wait_evidence = wait
        with self.assertRaisesRegex(land.LandError, "main is moving: wait for a quiet main or coordinate a landing slot"):
            lander.land()
        self.assertEqual(lander.calls.count("wait_evidence ci/T-1"), land.MAX_EVIDENCE)
        subjects = subprocess.run(["git", "log", "--format=%s", "main"], cwd=self.r.origin, capture_output=True,
                                  text=True).stdout.splitlines()
        self.assertEqual(subjects[0], "feat: m3")
        self.assertNotIn("feat: b", subjects)

    def test_unreadable_workflow_inputs_treat_a_docs_move_as_code(self):
        (self.r.work / ".github/paths/w.txt").unlink()
        commit(self.r.work, {"src/b.rs": "x\n", "CHANGELOG.md": "# Changelog\n\n## [Unreleased]\n\n- start\n- b\n"}, "feat: b")
        lander = self.r.lander(before_push=lambda: self.r.push_upstream({"docs/ROADMAP.md": "x\n"}, "docs: roadmap"))
        lander.land()
        self.assertEqual(lander.calls.count("wait_evidence ci/T-1"), 2)

    def test_two_code_moves_still_land(self):
        commit(self.r.work, {"src/b.rs": "x\n", "CHANGELOG.md": "# Changelog\n\n## [Unreleased]\n\n- start\n- b\n"}, "feat: b")

        def move(n):
            return lambda: self.r.push_upstream({f"src/m{n}.rs": f"fn m{n}() {{}}\n"}, f"feat: m{n}")
        lander = self.r.lander(before_push=[move(1), move(2)])
        sha = lander.land()
        self.assertEqual(self.r.origin_head(), sha)
        self.assertIn("reason: re-evidenced (evidence rounds 3)", lander.record)
        self.assertEqual(lander.evidenced[-1], sha)

    def test_lock_contention_waits_then_times_out(self):
        commit(self.r.work, {"src/b.rs": "x\n", "CHANGELOG.md": "# Changelog\n\n## [Unreleased]\n\n- start\n- b\n"}, "feat: b")
        lander = self.r.lander()
        lander.lock_wait_seconds = 0.3
        held = lander.lock()
        with held:
            before = self.r.origin_head()
            start = time.monotonic()
            with self.assertRaisesRegex(land.LandError, rf"another landing holds .*pid {os.getpid()} started "):
                self.r.lander(lock_wait=0.3).land()
            self.assertGreaterEqual(time.monotonic() - start, 0.3)
            self.assertEqual(self.r.origin_head(), before)
        self.assertFalse(held.holder.exists(), "the holder note goes with the lock")

    def test_lock_contention_waits_for_the_holder(self):
        commit(self.r.work, {"src/b.rs": "x\n", "CHANGELOG.md": "# Changelog\n\n## [Unreleased]\n\n- start\n- b\n"}, "feat: b")
        import threading
        held = self.r.lander().lock()
        held.__enter__()
        t = threading.Timer(0.4, held.__exit__, (None, None, None))
        t.start()
        start = time.monotonic()
        sha = self.r.lander(lock_wait=10).land()
        t.join()
        self.assertGreaterEqual(time.monotonic() - start, 0.3)
        self.assertEqual(self.r.origin_head(), sha)

    def test_the_lock_is_per_repository_in_the_configured_dir(self):
        lock = self.r.lander().lock()
        self.assertEqual(lock.path.parent, Path(os.environ[land.LOCK_DIR_ENV]))
        self.assertTrue(lock.path.name.endswith(".lock"))
        self.assertIn("origin.git", lock.path.name)

    def test_overlaps(self):
        self.assertFalse(land.overlaps(["src/a.rs", "CHANGELOG.md"], ["src/c.rs", "CHANGELOG.md"]))
        self.assertTrue(land.overlaps(["src/a.rs"], ["src/a.rs"]))
        self.assertTrue(land.overlaps(["src/a.rs"], ["Cargo.lock"]))
        self.assertTrue(land.overlaps(["src/a.rs"], ["src/lib.rs"]))
        self.assertFalse(land.overlaps(["docs/x.md"], ["docs/x.md"]))
        for t in ["fuzz/Cargo.toml", "deny.toml", "scripts/affected_tests.py", "src/m/mod.rs",
                  "include/alice.h", ".github/workflows/ci.yml", "examples/a.rs", "benches/b.rs",
                  "fuzz/fuzz_targets/f.rs", "bindings/c/alice.h", "unreal-plugin/x.cpp", "cbindgen.toml"]:
            self.assertTrue(land.overlaps(["src/a.rs"], [t]), t)

    def test_main_moving_before_the_push_is_retried(self):
        commit(self.r.work, {"src/b.rs": "x\n", "CHANGELOG.md": "# Changelog\n\n## [Unreleased]\n\n- start\n- b\n"}, "feat: b")
        hook = lambda: self.r.push_upstream({"docs/wiring-status.md": "bot\n"}, "docs: wiring status")  # noqa: E731
        lander = self.r.lander(before_push=hook)
        sha = lander.land()
        self.assertEqual(self.r.origin_head(), sha)
        self.assertGreaterEqual(lander.calls.count("checks"), 2)

    def test_an_ambient_git_env_does_not_change_the_landed_identity(self):
        # land.py's own git processes (the rebase included) under a shell that exports
        # another identity, another repository and injected config: the landed commits still
        # carry the landing identity, and this checkout (not `elsewhere`) is landed
        commit(self.r.work, {"src/b.rs": "x\n", "CHANGELOG.md": "# Changelog\n\n## [Unreleased]\n\n- start\n- b\n"}, "feat: b")
        git(self.r.work, "-c", "user.email=me@machine.local", "commit", "-q", "--amend", "--no-edit")  # forces a rebase
        elsewhere = Path(tempfile.mkdtemp())
        subprocess.run(["git", "init", "-q", str(elsewhere)], check=True)
        self.addCleanup(shutil.rmtree, elsewhere, True)
        marker = hostile_hooks(elsewhere)
        hostile = hostile_env(elsewhere)
        del hostile["LAND_IDENTITY"]  # read at import; the refusal of a denied override is tested in Identity
        os.environ.update(hostile)
        lander = self.r.lander()
        sha = lander.land()
        for k in hostile:
            del os.environ[k]
        self.assertIn("rebase", lander.calls)
        self.assertEqual(self.r.origin_head(), sha)
        people = git(self.r.work, "log", "-3", "--format=%an <%ae>|%cn <%ce>|%cd", "--date=format:%Y").splitlines()
        for line in people:
            author, committer, year = line.split("|")
            self.assertEqual(committer, DEFAULT_IDENTITY, people)
            self.assertNotEqual(year, "2001", people)
        self.assertEqual(git(self.r.work, "log", "-1", "--format=%an <%ae>", "HEAD~1"), DEFAULT_IDENTITY)
        self.assertEqual(subprocess.run(["git", "-C", str(elsewhere), "rev-list", "--all"], capture_output=True,
                                        text=True).stdout, "", "nothing was written to the other repository")
        self.assertFalse(marker.exists(), "no injected hook ran")

    def test_an_ambient_git_env_does_not_force_a_rebase(self):
        # already on main with the landing identity: the evidenced SHA lands unchanged
        commit(self.r.work, {"src/b.rs": "x\n", "CHANGELOG.md": "# Changelog\n\n## [Unreleased]\n\n- start\n- b\n"}, "feat: b")
        mine = git(self.r.work, "rev-parse", "HEAD")
        elsewhere = Path(tempfile.mkdtemp())
        subprocess.run(["git", "init", "-q", str(elsewhere)], check=True)
        self.addCleanup(shutil.rmtree, elsewhere, True)
        hostile = hostile_env(elsewhere)
        del hostile["LAND_IDENTITY"]
        os.environ.update(hostile)
        lander = self.r.lander()
        sha = lander.land()
        for k in hostile:
            del os.environ[k]
        self.assertNotIn("rebase", lander.calls)
        self.assertEqual(sha, lander.evidenced[0])
        self.assertEqual(git(self.r.work, "rev-parse", "HEAD~1"), mine)  # ours, then the ledger commit

    def test_the_landed_identity_is_read_back_from_the_remote(self):
        commit(self.r.work, {"src/b.rs": "x\n", "CHANGELOG.md": "# Changelog\n\n## [Unreleased]\n\n- start\n- b\n"}, "feat: b")
        lander = self.r.lander()
        sha = lander.land()
        lines = [l for l in lander.record if l.startswith("landed identity: ")]
        landed = git(self.r.work, "rev-list", "--reverse", f"{sha}~2..{sha}").split()
        self.assertEqual(len(lines), len(landed) + 1, lines)  # every landed commit, plus the API's tip
        for c in landed:
            self.assertIn(f"landed identity: {c[:7]} author {DEFAULT_IDENTITY} committer {DEFAULT_IDENTITY} (remote)", lines)
        self.assertIn(f"landed identity: {sha[:7]} author {DEFAULT_IDENTITY} committer {DEFAULT_IDENTITY} (GitHub API)", lines)
        self.assertIn("api", lander.calls)

    def test_a_wrong_identity_from_the_api_says_revert_or_fix_now(self):
        commit(self.r.work, {"src/b.rs": "x\n", "CHANGELOG.md": "# Changelog\n\n## [Unreleased]\n\n- start\n- b\n"}, "feat: b")

        class Wrong(FakeLander):
            def api_commit_identity(self, sha):
                return (NAME, EMAIL, "GitHub", "noreply@github.com")
        lander = Wrong(self.r.work, "T-1")
        with self.assertRaisesRegex(land.LandError, "REVERT OR FIX NOW: landed commit identity on main .*\n  .* committer "
                                                    "`GitHub <noreply@github.com>` \\(GitHub API\\)"):
            lander.land()
        self.assertTrue(any(l.endswith("committer GitHub <noreply@github.com> (GitHub API)") for l in lander.record))

    def test_a_wrong_identity_read_by_git_says_revert_or_fix_now(self):
        commit(self.r.work, {"src/b.rs": "x\n", "CHANGELOG.md": "# Changelog\n\n## [Unreleased]\n\n- start\n- b\n"}, "feat: b")

        class Wrong(FakeLander):
            # the remote reads a different committer than the local check saw (the backstop)
            pushed = False

            def check_push_identity(self, before):
                super().check_push_identity(before)
                self.pushed = True

            def git(self, *a, check=True):
                out = super().git(*a, check=check)
                if self.pushed and a[:3] == ("log", "-1", "--format=%an%x00%ae%x00%cn%x00%ce") \
                        and self.calls[-1:] != ["api"]:
                    return out.rsplit("\0", 2)[0] + "\0Someone Else\0someone@else.invalid"
                return out
        with self.assertRaisesRegex(land.LandError, "(?s)REVERT OR FIX NOW: landed commit identity.*committer "
                                                    "`Someone Else <someone@else.invalid>` \\(remote\\): not.*"
                                                    "fix forward with a new commit.*do not rewrite"):
            Wrong(self.r.work, "T-1").land()

    def test_a_wrong_identity_before_the_push_refuses_to_push(self):
        commit(self.r.work, {"src/b.rs": "x\n", "CHANGELOG.md": "# Changelog\n\n## [Unreleased]\n\n- start\n- b\n"}, "feat: b")
        before = self.r.origin_head()
        for bad in ("Someone Else\0someone@else.invalid", "web-flow\0x@y.invalid"):
            class Wrong(FakeLander):
                def check_push_identity(self, before_push):
                    real = self.git

                    def fake(*a, check=True):
                        out = real(*a, check=check)
                        if a[:3] == ("log", "-1", "--format=%an%x00%ae%x00%cn%x00%ce"):
                            return out.rsplit("\0", 2)[0] + "\0" + bad
                        return out
                    self.git = fake
                    try:
                        super().check_push_identity(before_push)
                    finally:
                        self.git = real
            with self.assertRaisesRegex(land.LandError, "(?s)refusing to push to main: commit identity.*committer.*\\(local\\)"):
                Wrong(self.r.work, "T-1").land()
            self.assertEqual(self.r.origin_head(), before, "nothing reached main")

    def test_the_local_identity_check_reads_the_pushed_range(self):
        commit(self.r.work, {"src/b.rs": "x\n", "CHANGELOG.md": "# Changelog\n\n## [Unreleased]\n\n- start\n- b\n"}, "feat: b")
        seen = []

        class Spy(FakeLander):
            def identity_rows(self, rev_range, source):
                rows = super().identity_rows(rev_range, source)
                seen.append((source, len(rows)))
                return rows
        sha = Spy(self.r.work, "T-1").land()
        self.assertEqual(seen[0], ("local", 2))   # ours and the ledger commit
        self.assertEqual(seen[1], ("remote", 2))
        self.assertEqual(self.r.origin_head(), sha)

    def test_an_unreadable_api_commit_says_revert_or_fix_now(self):
        commit(self.r.work, {"src/b.rs": "x\n", "CHANGELOG.md": "# Changelog\n\n## [Unreleased]\n\n- start\n- b\n"}, "feat: b")

        class NoApi(FakeLander):
            def api_commit_identity(self, sha):
                raise land.LandError("HTTP 404")
        with self.assertRaisesRegex(land.LandError, "(?s)REVERT OR FIX NOW: landed commit identity.*unreadable: HTTP 404"):
            NoApi(self.r.work, "T-1").land()

    def test_landed_identity_problems(self):
        ok = ("a" * 40, NAME, EMAIL, NAME, EMAIL, "remote")
        self.assertEqual(land.landed_identity_problems([ok], DEFAULT_IDENTITY), [])
        self.assertIn("compared nothing", land.landed_identity_problems([], DEFAULT_IDENTITY)[0])
        for i, field in ((1, "author"), (3, "committer")):
            row = list(ok)
            row[i] = "Other"
            p = land.landed_identity_problems([tuple(row)], DEFAULT_IDENTITY)
            self.assertEqual(len(p), 1, p)
            self.assertIn(f"aaaaaaa {field} `Other <{EMAIL}>` (remote): not", p[0])
        # a denied identity is named as such even when LAND_IDENTITY were that identity
        p = land.landed_identity_problems([("b" * 40, "web-flow", "x@y", "web-flow", "x@y", "GitHub API")], "web-flow <x@y>")
        self.assertEqual(len(p), 2)
        self.assertIn("is a GitHub identity", p[0])

    def test_the_api_reader_parses_gh_output(self):
        d = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, d, True)
        (d / "gh.py").write_text(FAKE_GH, encoding="utf-8")
        state = d / "state.json"
        state.write_text(json.dumps({"calls": [], "api": {"repos/o/r/commits/abc": {"commit": {
            "author": {"name": NAME, "email": EMAIL}, "committer": {"name": "GitHub", "email": "noreply@github.com"}}}}}))
        os.environ["FAKE_GH_STATE"] = str(state)
        self.addCleanup(os.environ.pop, "FAKE_GH_STATE", None)

        class L(land.Lander):
            def slug(self):
                return "o/r"
        lnd = L(self.r.work, "T", log=lambda *_: None)
        lnd.gh_cmd = [sys.executable, str(d / "gh.py")]
        self.assertEqual(lnd.api_commit_identity("abc"), (NAME, EMAIL, "GitHub", "noreply@github.com"))
        with self.assertRaisesRegex(land.LandError, "gh api --hostname github.com repos/o/r/commits/def failed"):
            lnd.api_commit_identity("def")
        state.write_text(json.dumps({"calls": [], "api": {"repos/o/r/commits/abc": {"sha": "abc"}}}))
        with self.assertRaisesRegex(land.LandError, "no author / committer"):
            lnd.api_commit_identity("abc")

    def test_a_repository_chosen_by_the_environment_is_refused(self):
        import contextlib
        import io
        for var in land.REFUSED_ENV:
            os.environ[var] = str(self.r.upstream)
            err = io.StringIO()
            with contextlib.redirect_stderr(err):
                rc = land.main(["--id", "x", "--dry-run"])
            del os.environ[var]
            self.assertEqual(rc, 2, var)
            self.assertIn(f"error: {var} set in the environment", err.getvalue())
        os.environ["GIT_DIR"], os.environ["GIT_NAMESPACE"] = "/x", "n"
        self.assertEqual(land.refused_env(), ["GIT_DIR", "GIT_NAMESPACE"])
        del os.environ["GIT_DIR"], os.environ["GIT_NAMESPACE"]
        # the identity / config / ceiling variables are not refused (they are scrubbed)
        for var in ("GIT_COMMITTER_NAME", "GIT_AUTHOR_EMAIL", "GIT_CONFIG_COUNT", "GIT_CEILING_DIRECTORIES"):
            os.environ[var] = "x"
        self.assertEqual(land.refused_env(), [])

    def test_child_processes_get_the_clean_env(self):
        elsewhere = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, elsewhere, True)
        os.environ.update(hostile_env(elsewhere))
        lander = land.Lander(self.r.work, "T", log=lambda *_: None)
        probe = ("import os, re, sys; bad = [k for k in os.environ if re.match("
                 "r'GIT_(AUTHOR|COMMITTER)_|GIT_DIR$|GIT_WORK_TREE$|GIT_INDEX_FILE$|GIT_CONFIG_(COUNT|KEY|VALUE|PARAMETERS)', k)]; "
                 "sys.exit(1 if bad else 0)")
        lander.sh(sys.executable, "-c", probe)  # LandError if the child saw any of them
        # nothing ambient that the scrub matches; only the fixed values land.py sets itself
        self.assertEqual(sorted(k for k in lander.git_env if land.SCRUBBED_ENV_RE.match(k)
                                and lander.git_env[k] != land.CHILD_PYTHON_ENV.get(k)), [])

    def test_landed_commits_carry_the_fixed_committer(self):
        commit(self.r.work, {"src/b.rs": "x\n", "CHANGELOG.md": "# Changelog\n\n## [Unreleased]\n\n- start\n- b\n"}, "feat: b")
        git(self.r.work, "-c", "user.email=me@machine.local", "commit", "-q", "--amend", "--no-edit")
        # main has not moved: a plain rebase would keep the commit (and its committer) as is
        lander = self.r.lander()
        lander.land()
        self.assertIn("rebase", lander.calls)
        committers = git(self.r.work, "log", "-3", "--format=%ce").splitlines()
        self.assertTrue(all(c == EMAIL for c in committers), committers)

    def test_signature_in_a_message_is_refused(self):
        commit(self.r.work, {"docs/x.md": "x\n"}, "docs: x\n\nCo-Authored-By: Someone <a@b.c>")
        with self.assertRaisesRegex(land.LandError, "signature"):
            self.r.lander().land()

    def test_a_rewritten_changelog_line_does_not_come_back(self):
        # the base still carries `merge=union` (Repo default): the old wording must not survive
        cl = "# Changelog\n\n## [Unreleased]\n\n- start\n- old wording\n"
        self.r.push_upstream({"CHANGELOG.md": cl}, "docs: changelog")
        git(self.r.work, "pull", "-q", "--rebase", "origin", "main")
        commit(self.r.work, {"src/b.rs": "x\n", "CHANGELOG.md": cl.replace("old wording", "new wording")}, "fix: b")
        self.r.push_upstream({"CHANGELOG.md": cl + "- theirs\n"}, "fix: elsewhere")
        sha = self.r.lander().land()
        self.assertEqual(self.r.origin_head(), sha)
        text = (self.r.work / "CHANGELOG.md").read_text()
        self.assertIn("- new wording", text)
        self.assertIn("- theirs", text)
        self.assertNotIn("old wording", text)
        self.assertNotIn("<<<<<<<", text)

    def test_both_sides_rewriting_the_same_line_stops(self):
        cl = "# Changelog\n\n## [Unreleased]\n\n- start\n- old wording\n"
        self.r.push_upstream({"CHANGELOG.md": cl}, "docs: changelog")
        git(self.r.work, "pull", "-q", "--rebase", "origin", "main")
        commit(self.r.work, {"src/b.rs": "x\n", "CHANGELOG.md": cl.replace("old wording", "mine")}, "fix: b")
        self.r.push_upstream({"CHANGELOG.md": cl.replace("old wording", "theirs")}, "fix: elsewhere")
        upstream_head = self.r.origin_head()
        with self.assertRaisesRegex(land.LandError, "both sides changed the same lines"):
            self.r.lander().land()
        self.assertEqual(self.r.origin_head(), upstream_head)
        self.assertFalse((self.r.work / ".git" / "rebase-merge").exists(), "the rebase was aborted")

    def test_merge_conflict_hunks(self):
        add_add = "a\n<<<<<<< o\nx\n||||||| b\n=======\ny\n>>>>>>> t\nz\n"
        self.assertEqual(land.merge_conflict_hunks(add_add), "a\nx\ny\nz\n")
        rewrite_vs_add = "<<<<<<< o\nnew\n||||||| b\nold\n=======\nold\nmore\n>>>>>>> t\n"
        self.assertEqual(land.merge_conflict_hunks(rewrite_vs_add), "new\nmore\n")
        add_vs_rewrite = "<<<<<<< o\nold\nmore\n||||||| b\nold\n=======\nnew\n>>>>>>> t\n"
        self.assertEqual(land.merge_conflict_hunks(add_vs_rewrite), "more\nnew\n")
        with self.assertRaises(land.LandError):
            land.merge_conflict_hunks("<<<<<<< o\nm\n||||||| b\nold\n=======\nt\n>>>>>>> t\n")

    def test_a_ci_ref_that_already_holds_head_is_not_pushed_again(self):
        commit(self.r.work, {"scripts/x.py": "print(1)\n"}, "ci: x")
        git(self.r.work, "push", "-q", "origin", "HEAD:refs/heads/ci/T-1")
        lander = self.r.lander()
        pushes = []
        real_git = lander.git

        def spy(*a, check=True):
            if a and a[0] == "push" and any(x.startswith("HEAD:refs/heads/ci/") for x in a):
                pushes.append(a)
            return real_git(*a, check=check)
        lander.git = spy
        lander.land()
        self.assertEqual(pushes, [], "the earlier ci/T-1 push is reused, not repeated")
        self.assertIn("wait_evidence ci/T-1", lander.calls)

    def test_union_merged_changelog_with_a_repeated_line_fails(self):
        cl = "# Changelog\n\n## [Unreleased]\n\n### Fixed\n- start\n"
        self.r.push_upstream({"CHANGELOG.md": cl}, "docs: changelog layout")
        git(self.r.work, "pull", "-q", "--rebase", "origin", "main")
        # the same line added next to different neighbours: the union driver keeps both copies
        commit(self.r.work, {"src/b.rs": "x\n", "CHANGELOG.md": cl + "- mine\n- same fix\n"}, "fix: b")
        self.r.push_upstream({"CHANGELOG.md": cl + "- same fix\n- theirs\n"}, "fix: elsewhere")
        with self.assertRaisesRegex(land.LandError, "appears 2 times"):
            self.r.lander().land()

    def test_modules_conflict_keeps_both_hand_written_changes(self):
        head = "| Module | Summary | Integration |\n|---|---|---|\n"
        base = head + "".join(f"| `{m}` | about {m} | step |\n" for m in "acdefg")
        self.r.push_upstream({"docs/MODULES.md": base}, "docs: modules")
        git(self.r.work, "pull", "-q", "--rebase", "origin", "main")
        # ours: a new row after `a` / main: `a` relabelled (generated column) and `g` reworded
        commit(self.r.work, {"docs/MODULES.md": base.replace("| `c`", "| `b` | second | binding |\n| `c`")},
               "docs: add b")
        self.r.push_upstream({"docs/MODULES.md": base.replace("| about a | step", "| about a | world API")
                              .replace("| about g |", "| third, revised |")}, "docs: regenerate")
        self.r.lander().land()
        text = (self.r.work / "docs/MODULES.md").read_text()
        self.assertIn("`b` | second", text)
        self.assertIn("third, revised", text)

    def test_modules_conflict_in_a_hand_written_cell_stops(self):
        head = "| Module | Summary | Integration |\n|---|---|---|\n"
        base = head + "| `a` | first | step |\n"
        self.r.push_upstream({"docs/MODULES.md": base}, "docs: modules")
        git(self.r.work, "pull", "-q", "--rebase", "origin", "main")
        commit(self.r.work, {"docs/MODULES.md": base.replace("first", "mine")}, "docs: a mine")
        self.r.push_upstream({"docs/MODULES.md": base.replace("first", "theirs")}, "docs: a theirs")
        with self.assertRaisesRegex(land.LandError, "hand-written parts conflict"):
            self.r.lander().land()

    def test_ci_ref_owned_by_someone_else_is_not_overwritten(self):
        git(self.r.upstream, "pull", "-q", "--rebase", "origin", "main")
        commit(self.r.upstream, {"scripts/other.py": "x\n"}, "ci: other")
        git(self.r.upstream, "push", "-q", "origin", "HEAD:refs/heads/ci/T-1")
        commit(self.r.work, {"scripts/x.py": "print(1)\n"}, "ci: x")
        refused = self.r.lander()
        with self.assertRaisesRegex(land.LandError, r"holds other commits .*land\.py --id T-1 --replace-ci"):
            refused.land()
        self.assertEqual(refused.preflight_runs, 0, "refused before the preparation, not after it")
        with self.assertRaisesRegex(land.LandError, "holds other commits"):
            self.r.lander(dry_run=True).land()   # a dry run says so too
        self.r.lander(replace_ci=True).land()  # explicit: an earlier attempt of ours

    def test_ci_ref_from_our_earlier_attempt_is_reused(self):
        commit(self.r.work, {"scripts/x.py": "print(1)\n"}, "ci: x")
        git(self.r.work, "push", "-q", "origin", "HEAD:refs/heads/ci/T-1")
        # the same patch with a new hash (an earlier attempt was rebased): not an ancestor, still ours
        git(self.r.work, "commit", "-q", "--amend", "--no-edit", "--date", "2001-01-01T00:00:00")
        self.r.lander().land()

    def test_dry_run_pushes_nothing(self):
        before = self.r.origin_head()
        commit(self.r.work, {"scripts/x.py": "print(1)\n"}, "ci: x")
        lander = self.r.lander(dry_run=True)
        lander.land()
        self.assertEqual(self.r.origin_head(), before)
        self.assertNotIn("wait_evidence ci/T-1", lander.calls)


FAKE_GH = r"""import json, os, sys
path = os.environ["FAKE_GH_STATE"]
st = json.load(open(path, encoding="utf-8"))
a = sys.argv[1:]
st["calls"].append(a)
# what gh would read from its environment
st.setdefault("envs", []).append({k: v for k, v in os.environ.items()
                                  if k.startswith(("GH_", "GITHUB_")) or "PROXY" in k.upper() or k.startswith("SSL_")})
rc = 0
if st.get("fail"):
    # a failure gh reports (its stderr), one per call while the list lasts
    print(st["fail"].pop(0), file=sys.stderr)
    rc = 1
elif a[:2] == ["auth", "status"]:
    ok = st.get("auth", True)
    print("github.com\n  Logged in to github.com account someone" if ok else "github.com\n  X Failed to log in",
          file=sys.stderr)
    rc = 0 if ok else 1
elif a[:2] == ["run", "list"]:
    i = min(st["polls"], len(st["list"]) - 1)
    st["polls"] += 1
    print(json.dumps(st["list"][i] + st["added"], ensure_ascii=True))
elif a[:2] == ["run", "view"]:
    print(json.dumps({"jobs": st["jobs"].get(a[2], [])}, ensure_ascii=True))
elif a[:1] == ["api"]:
    path_arg = [x for i, x in enumerate(a[1:], 1) if x != "--hostname" and a[i - 1] != "--hostname"][0]
    if path_arg in st.get("api", {}):
        print(json.dumps(st["api"][path_arg]))
    elif path_arg == "rate_limit":
        # a GitHub with plenty of quota unless the test says otherwise
        print(json.dumps({"resources": {"core": {"remaining": 4999, "limit": 5000, "reset": 1700000000}}}))
    else:
        print("HTTP 404", file=sys.stderr)
        rc = 1
elif a[:2] == ["workflow", "run"]:
    st["dispatched"].append(a[2])
    st["added"] += st["on_dispatch"].get(a[2], [])
else:
    print("unexpected gh " + " ".join(a), file=sys.stderr)
    rc = 2
json.dump(st, open(path, "w", encoding="utf-8"))
sys.exit(rc)
"""

SHA = "a" * 40
ROOT = Path(__file__).resolve().parent.parent


def ok_run(name: str, rid: int, **k) -> dict:
    return {"workflowName": name, "headSha": SHA, "databaseId": rid, "status": "completed",
            "conclusion": "success", "event": "push", "createdAt": "2026-10-12T00:00:00Z", **k}


class GlobalGate(Isolated):
    """land.py runs git with core.hooksPath=/dev/null (no repository hook runs), so before each push it runs the
    account's pre-push gate itself (found through the global core.hooksPath) with the exact lines git would hand that
    hook, and its preflight through the hooks checkout's run-preflight.sh (which writes the receipt the gate asks for);
    a gate that refuses, is missing or cannot be trusted stops the landing before anything is sent (2026-10-29)"""

    def gate_lines(self) -> list[str]:
        log = self.cc / "gate.log"
        return log.read_text().splitlines() if log.exists() else []

    def land_b(self, **k):
        commit(self.r.work, {"src/b.rs": "x\n", "CHANGELOG.md": "# Changelog\n\n## [Unreleased]\n\n- start\n- b\n"}, "feat: b")
        return self.r.lander(**k)

    def origin_main(self) -> str:
        return subprocess.run(["git", "--git-dir", str(self.r.origin), "rev-parse", "main"], capture_output=True,
                              text=True).stdout.strip()

    def test_the_gate_gets_git_s_lines_for_every_push(self):
        lander = self.land_b()
        before = self.origin_main()
        sha = lander.land()
        url = lander.git("remote", "get-url", "--push", "origin")
        zeros = "0" * 40
        self.assertEqual(self.gate_lines(), [
            f"ARGV origin {url}", f"{sha} {sha} refs/heads/ci/T-1 {zeros}",   # the evidence push
            f"ARGV origin {url}", f"{sha} {sha} refs/heads/main {before}",      # the landing
            f"ARGV origin {url}", f"(delete) {zeros} refs/heads/ci/T-1 {sha}",  # the evidence branch removed
        ])

    def test_the_lines_are_the_ones_git_hands_a_hook(self):
        # a recording hook that refuses: git hands it its lines for the same push and sends nothing
        rec = self.r.dir / "rec"
        rec.mkdir()
        (rec / "pre-push").write_text("#!/bin/sh\necho \"ARGV $1 $2\" >> \"$(dirname \"$0\")/got\"\ncat >> \"$(dirname \"$0\")/got\"\nexit 1\n")
        (rec / "pre-push").chmod(0o755)
        lander = self.land_b()
        before = self.origin_main()
        sha = lander.land()
        subprocess.run(["git", "-C", str(self.r.work), "update-ref", "refs/heads/probe", sha], check=True)
        subprocess.run(["git", "--git-dir", str(self.r.origin), "update-ref", "refs/heads/main", before], check=True)
        subprocess.run(["git", "-C", str(self.r.work), "-c", f"core.hooksPath={rec}", "push", "-q", "origin",
                        f"{sha}:refs/heads/main"], capture_output=True)
        got = (rec / "got").read_text().splitlines()
        self.assertEqual(got, self.gate_lines()[2:4], "land.py's line for the landing is not the one git hands a hook")

    def test_a_refusing_gate_sends_nothing(self):
        (self.cc / "hooks" / "rc").write_text("1\n")
        lander = self.land_b()
        before = self.origin_main()
        with self.assertRaises(land.LandError) as e:
            lander.land()
        self.assertIn("gate refused", str(e.exception))
        self.assertEqual(self.origin_main(), before, "main moved although the gate refused")

    def test_a_missing_gate_refuses_before_any_push(self):
        (self.cc / "hooks" / "git_pre_push.py").unlink()
        lander = self.land_b()
        before = self.origin_main()
        with self.assertRaises(land.LandError) as e:
            lander.land()
        self.assertIn("hooks checkout", str(e.exception))
        self.assertEqual(self.origin_main(), before)

    def test_another_owner_is_refused(self):
        (self.cc / ".git" / "config").write_text(f'[remote "origin"]\n\turl = git@github.com:someone/{STAND_IN_REPO}.git\n')
        with self.assertRaises(land.LandError) as e:
            land.hooks_tool("hooks/git_pre_push.py")
        self.assertIn("origin", str(e.exception))

    def test_a_repository_name_hash_mismatch_is_refused(self):
        (self.cc / ".git" / "config").write_text(f'[remote "origin"]\n\turl = git@github.com:{land.HOOKS_OWNER}/other-repo.git\n')
        with self.assertRaises(land.LandError) as e:
            land.hooks_tool("hooks/git_pre_push.py")
        self.assertIn("origin", str(e.exception))

    def test_an_include_in_the_global_config_is_refused(self):
        with (self.home / ".gitconfig").open("a") as f:
            f.write("[include]\n\tpath = ~/.gitconfig.local\n")
        with self.assertRaises(land.LandError) as e:
            land.hooks_tool("hooks/git_pre_push.py")
        self.assertIn("include", str(e.exception))

    def test_a_missing_global_hooks_path_is_refused(self):
        (self.home / ".gitconfig").write_text("[user]\n\tname = x\n")
        with self.assertRaises(land.LandError) as e:
            land.hooks_tool("hooks/git_pre_push.py")
        self.assertIn("core.hooksPath", str(e.exception))

    def test_a_hooks_path_outside_any_repository_is_refused(self):
        # the hooks path is moved out of the trusted checkout into a directory no repository holds
        loose = self.r.dir / "loose-hooks"
        (loose / "git-hooks").mkdir(parents=True)
        (self.home / ".gitconfig").write_text(f"[core]\n\thooksPath = {loose / 'git-hooks'}\n")
        with self.assertRaises(land.LandError) as e:
            land.hooks_tool("hooks/git_pre_push.py")
        self.assertIn("no repository", str(e.exception))

    def test_a_gate_linked_from_outside_is_refused(self):
        outside = self.r.dir / "elsewhere.py"
        outside.write_text("import sys; sys.exit(0)\n")
        gate = self.cc / "hooks" / "git_pre_push.py"
        gate.unlink()
        gate.symlink_to(outside)
        with self.assertRaises(land.LandError) as e:
            land.hooks_tool("hooks/git_pre_push.py")
        self.assertIn("outside", str(e.exception))

    def test_no_hatch_of_the_caller_reaches_the_gate(self):
        # (2026-10-30: ALICE_PREFLIGHT_SKIP=1 before land.py passed the gate's receipt step) the gate gets an allowlisted
        # environment: no known escape hatch, and no future one, gets through
        hatches = ("ALICE_PREFLIGHT_SKIP", "ALICE_WIRING_SKIP", "ALICE_VERSION_GATE_SKIP", "COMMIT_IDENTITY_SKIP",
                   "IDENTICAL_COPIES_SKIP", "FUTURE_GATE_SKIP", "ALICE_SIBLING_CACHE")
        for k in hatches:
            os.environ[k] = "1"
        self.addCleanup(lambda: [os.environ.pop(k, None) for k in hatches])
        self.land_b().land()
        seen = (self.cc / "gate-env.log").read_text().split()
        for k in hatches:
            self.assertNotIn(k, seen, f"{k} reached the gate")
        self.assertTrue({"PATH", "HOME"} <= set(seen), seen)
        for k in seen:
            self.assertTrue(k in land.GATE_ENV_KEYS or k == "HOME" or k.startswith("LC_") or k == "__CF_USER_TEXT_ENCODING",
                            f"{k} is not on the gate's allowlist")

    def test_the_preflight_starts_the_bash_bash_program_names(self):
        # (on Windows that is Git's bash, not System32's WSL launcher: the call must go through bash_program)
        # the program started is the one bash_program() returned: a wrapper records each answer and returns the real one
        # (a stand-in shell script would not start on Windows, CreateProcess runs no `#!` file)
        old = land.bash_program
        given: list[str] = []

        def recorded(*a, **k):
            given.append(shutil.which(old(*a, **k)) or old(*a, **k))  # (absolute, so a bare `bash` is told apart)
            return given[-1]

        started: list[str] = []
        real_run = land.subprocess.run

        def run(cmd, *a, **k):
            started.append(list(cmd)[0])
            return real_run(cmd, *a, **k)

        land.bash_program = recorded
        self.addCleanup(setattr, land, "bash_program", old)
        land.subprocess.run = run
        self.addCleanup(setattr, land.subprocess, "run", real_run)
        land.Lander.run_preflight(self.r.lander())
        self.assertTrue(given, "the preflight did not ask bash_program() for its bash")
        self.assertIn(given[-1], started, "the preflight did not start bash_program()'s bash")
        self.assertTrue((self.cc / "run-preflight.log").exists(), "the preflight runner did not run")

    def test_scip_index_starts_the_bash_bash_program_names(self):
        # the second shell child (regenerate's scip_index.sh) also goes through bash_program: on Windows a plain
        # `bash` is System32's WSL launcher; the first child started is stopped there (no index is built)
        lander = self.r.lander()  # (built first: it runs git itself)
        lander.scip_dir = Path(tempfile.mkdtemp(prefix="land-scip-test-"))
        self.addCleanup(shutil.rmtree, lander.scip_dir, True)
        old = land.bash_program
        given: list[str] = []

        def recorded(*a, **k):
            given.append(shutil.which(old(*a, **k)) or old(*a, **k))  # (absolute, so a bare `bash` is told apart)
            return given[-1]

        class Stop(Exception):
            pass

        started: list[list[str]] = []
        real_run = land.subprocess.run

        def run(cmd, *a, **k):
            started.append(list(cmd))
            raise Stop

        land.bash_program = recorded
        self.addCleanup(setattr, land, "bash_program", old)
        land.subprocess.run = run
        self.addCleanup(setattr, land.subprocess, "run", real_run)
        with self.assertRaises(Stop):
            land.Lander.regenerate(lander)
        self.assertTrue(given, "regenerate did not ask bash_program() for its bash")
        self.assertEqual(started[0][:2], [given[-1], "scripts/scip_index.sh"],
                         "scip_index.sh was not started with bash_program()'s bash")

    def test_the_preflight_runs_through_run_preflight_fast(self):
        lander = self.r.lander()
        land.Lander.run_preflight(lander)
        self.assertEqual((self.cc / "run-preflight.log").read_text().split(),
                         [Path(lander.root).as_posix(), "--fast", "--class", "land"])


SCIP_READERS = ("integration_levels.py", "scip_reach.py", "audit_refs.py")


class ScipOutsideTarget(Isolated):
    """land.py keeps the SCIP index out of the repository's target/: scip_index.sh writes into the landing's own
    temporary directory and every reader is given it with --scip (2026-10-31: the index in target/scip made target/
    without CACHEDIR.TAG, and run-preflight refused the landing's own target as not cargo's)"""

    def record(self, lander):
        """the real regenerate and run_checks on `lander`, every child recorded and none started"""
        started: list[list[str]] = []
        real_run = land.subprocess.run

        def run(cmd, *a, **k):
            started.append([str(x) for x in cmd])
            return subprocess.CompletedProcess(cmd, 0, "", "")

        land.subprocess.run = run
        self.addCleanup(setattr, land.subprocess, "run", real_run)
        lander.regenerate_public_api = lambda: None
        lander.check_changelog = lambda: None
        land.Lander.regenerate(lander)
        land.Lander.run_checks(lander)
        land.subprocess.run = real_run
        return started

    def test_the_index_goes_to_the_landing_s_own_directory_and_every_reader_is_told(self):
        lander = self.r.lander()
        scip = Path(tempfile.mkdtemp(prefix="land-scip-test-"))
        self.addCleanup(shutil.rmtree, scip, True)
        lander.scip_dir = scip
        started = self.record(lander)
        idx = [c for c in started if c[-2:-1] == ["scripts/scip_index.sh"] or "scripts/scip_index.sh" in c]
        self.assertEqual(len(idx), 1, started)
        self.assertEqual(idx[0][-1], scip.as_posix(), "scip_index.sh wrote to its default (target/scip)")
        readers = [c for c in started if any(c_i.endswith(r) for c_i in c for r in SCIP_READERS)]
        self.assertGreaterEqual(len(readers), 4, readers)  # (two writers and two checks)
        for c in readers:
            with self.subTest(cmd=" ".join(c[1:3])):
                self.assertIn("--scip", c)
                self.assertEqual(c[c.index("--scip") + 1], scip.as_posix())
        self.assertFalse(any("target" in Path(x).parts for c in started for x in c), started)
        self.assertFalse((lander.root / "target").exists(), "target/ was made before the preflight")

    def test_no_index_directory_is_a_refusal_not_target_scip(self):
        lander = self.r.lander()
        lander.scip_dir = None
        with self.assertRaises(land.LandError):
            self.record(lander)

    def test_the_index_directory_is_the_landing_s_and_goes_on_failure(self):
        lander = self.r.lander()
        seen = []
        with self.assertRaises(RuntimeError):
            with land.Lander.own_copy(lander):
                seen.append(lander.scip_dir)
                self.assertTrue(lander.scip_dir.is_dir())
                self.assertNotIn(Path(lander.root).resolve(), lander.scip_dir.resolve().parents,
                                 "the index directory is inside the landing's tree")
                raise RuntimeError("a landing that fails")
        self.assertFalse(seen[0].exists(), "the index directory outlived a failed landing")
        self.assertIsNone(lander.scip_dir)

    def test_no_reader_in_land_s_call_path_falls_back_to_target_scip(self):
        # static: every call of a SCIP reader in land.py names --scip, and every ledger writer that reads the index is
        # marked so (ledgers.WRITERS, needs_index), which is how regenerate gives it --scip; 0 call sites is a failure
        src = (REAL_ROOT / "scripts" / "land.py").read_text(encoding="utf-8")
        sites = [ln for ln in src.splitlines() if any(f'"scripts/{r}"' in ln for r in SCIP_READERS)]
        self.assertGreater(len(sites), 0, "no SCIP reader call site found in land.py (the test compared nothing)")
        for ln in sites:
            with self.subTest(line=ln.strip()):
                self.assertIn("--scip", ln)
        from ledgers import WRITERS
        writers = [(name, argv, needs) for name, argv, needs in WRITERS if any(r in " ".join(argv) for r in SCIP_READERS)]
        self.assertGreater(len(writers), 0, "no ledger writer reads the index (the test compared nothing)")
        for name, argv, needs in writers:
            with self.subTest(writer=name):
                self.assertTrue(needs, f"{name} reads the index but is not marked as needing it (no --scip)")
        self.assertNotIn('"scripts/scip_index.sh")', src, "scip_index.sh is started without an output directory")


class BashProgram(unittest.TestCase):
    """the bash land.py starts its shell children with (scripts/bash_path.find_bash): Git's on Windows, never System32's
    bash.exe, which is the WSL launcher and runs no script (2026-10-30: the landing's preflight failed on Windows)"""

    def setUp(self):
        self.d = Path(tempfile.mkdtemp(prefix="bash-path-"))
        self.addCleanup(shutil.rmtree, self.d, True)

    def test_git_s_bash_next_to_git_on_windows(self):
        git = self.d / "Git" / "cmd" / "git.exe"
        bash = self.d / "Git" / "bin" / "bash.exe"
        for f in (git, bash):
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_text("")
        self.assertEqual(land.find_bash(str(git), is_windows=True, which=lambda _: r"C:\Windows\System32\bash.exe"),
                         str(bash))

    def test_the_system32_launcher_is_refused(self):
        found = land.find_bash(str(self.d / "nogit" / "cmd" / "git.exe"), is_windows=True,
                               which=lambda name: r"C:\Windows\System32\bash.exe" if name == "bash" else None)
        self.assertIsNone(found, "System32's WSL launcher was taken as the bash")

    def test_another_bash_on_path_is_taken_on_windows(self):
        found = land.find_bash(str(self.d / "nogit" / "cmd" / "git.exe"), is_windows=True,
                               which=lambda name: r"C:\msys64\usr\bin\bash.exe" if name == "bash" else None)
        self.assertEqual(found, r"C:\msys64\usr\bin\bash.exe")

    def test_no_git_bash_stops_the_landing_on_windows(self):
        old = land.find_bash
        land.find_bash = lambda *a, **k: None
        self.addCleanup(setattr, land, "find_bash", old)
        with self.assertRaises(land.LandError) as e:
            land.bash_program(is_windows=True)
        self.assertIn("WSL", str(e.exception))

    def test_bash_on_the_fixed_path_elsewhere(self):
        self.assertEqual(land.bash_program(is_windows=False), "bash")


class BashParity(unittest.TestCase):
    """scripts/bash_path.find_bash (land.py's) and scripts/test_run_tests.py's find_bash (a shared file, so its own
    copy) give the same answer on the same inputs: Git's bash next to git, System32's launcher refused, nothing found"""

    def setUp(self):
        self.d = Path(tempfile.mkdtemp(prefix="bash-parity-"))
        self.addCleanup(shutil.rmtree, self.d, True)
        import test_run_tests  # (the registered copy)

        self.module = test_run_tests

    def both(self, which) -> tuple:
        """(the registered copy's answer, bash_path's answer), each on Windows with this `which`: only the registered
        copy's own module names `os` and `shutil` are replaced (pathlib keeps the real os, so paths stay native)"""
        import types
        from unittest import mock

        fake_os = types.SimpleNamespace(name="nt")
        fake_shutil = types.SimpleNamespace(which=which)
        with mock.patch.object(self.module, "os", fake_os), mock.patch.object(self.module, "shutil", fake_shutil):
            registered = self.module.find_bash()
        return registered, land.find_bash(None, is_windows=True, which=which)

    def git_with(self, *bash_rel: str) -> str:
        git = self.d / "Git" / "cmd" / "git.exe"
        git.parent.mkdir(parents=True, exist_ok=True)
        git.write_text("")
        for rel in bash_rel:
            f = self.d / "Git" / rel
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_text("")
        return str(git)

    def test_the_two_copies_agree(self):
        system32 = r"C:\Windows\System32\bash.exe"
        cases = {
            "git's bin/bash.exe": (self.git_with("bin/bash.exe"), system32),
        }
        for name, (git, bash) in cases.items():
            with self.subTest(case=name):
                which = lambda n, git=git, bash=bash: git if n == "git" else bash  # noqa: E731
                a, b = self.both(which)
                self.assertEqual(a, b)
                self.assertTrue(b and b.endswith("bash.exe") and "System32" not in b, b)
        shutil.rmtree(self.d / "Git")
        git = self.git_with("usr/bin/bash.exe")
        a, b = self.both(lambda n: git if n == "git" else system32)
        self.assertEqual(a, b)
        self.assertTrue(b and b.endswith("usr/bin/bash.exe".replace("/", os.sep)) or b.endswith("bash.exe"), b)
        shutil.rmtree(self.d / "Git")
        git = self.git_with()
        a, b = self.both(lambda n: git if n == "git" else system32)
        self.assertEqual((a, b), (None, None), "System32's launcher was taken")
        a, b = self.both(lambda n: None)
        self.assertEqual((a, b), (None, None), "a bash was found where there is none")


class WaitEvidence(Isolated):
    """wait_evidence against a fake `gh` on PATH (no network)."""

    def wf_root(self) -> Path:
        return self.wf_root_with_legs()

    def setUp(self):
        super().setUp()
        self.dir = Path(tempfile.mkdtemp())
        self.gh = self.dir / "gh.py"
        self.gh.write_text(FAKE_GH, encoding="utf-8")
        self.state = self.dir / "state.json"
        self.env = {k: os.environ.get(k) for k in ("FAKE_GH_STATE",)}
        os.environ["FAKE_GH_STATE"] = str(self.state)
        self.expected = land.expected_workflows(self.wf_root())
        self.names = {w["file"]: w["name"] for w in self.expected}

    def tearDown(self):
        for k, v in self.env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        shutil.rmtree(self.dir, ignore_errors=True)

    def green(self) -> list[dict]:
        """every expected workflow green; ci.yml and the after-landing workflow still running
        with their after-landing parts started"""
        runs = []
        for i, w in enumerate(self.expected, 1):
            if w["file"] in ("ci.yml", "unsafe-and-parallel.yml"):
                runs.append(ok_run(w["name"], i, status="in_progress", conclusion=""))
            else:
                runs.append(ok_run(w["name"], i))
        return runs

    def rid(self, f: str) -> int:
        return 1 + [w["file"] for w in self.expected].index(f)

    def ci_jobs(self, leg_status="in_progress", leg_concl="") -> list[dict]:
        return [{"name": "gate", "status": "completed", "conclusion": "success"},
                {"name": "Test (ubuntu-latest)", "status": "completed", "conclusion": "success"},
                {"name": "Test (macos-latest)", "status": leg_status, "conclusion": leg_concl},
                {"name": "Determinism tests (release, macos-latest)", "status": leg_status, "conclusion": leg_concl},
                {"name": "Clippy", "status": "completed", "conclusion": "success"}]

    def miri_jobs(self, heavy="in_progress", concl="") -> list[dict]:
        return [{"name": "Changed paths", "status": "completed", "conclusion": "success"},
                {"name": "loom (batch colouring protocol, --cfg loom)", "status": heavy, "conclusion": concl},
                {"name": "Miri (UB 検出、parallel feature)", "status": heavy, "conclusion": concl},
                {"name": "Gate", "status": "pending", "conclusion": ""}]

    def wait(self, lists, jobs=None, on_dispatch=None, at=SHA, root=None):
        root = root or self.wf_root()
        jobs = jobs if jobs is not None else {str(self.rid("ci.yml")): self.ci_jobs(),
                                              str(self.rid("unsafe-and-parallel.yml")): self.miri_jobs()}
        self.state.write_text(json.dumps({"list": lists, "jobs": jobs, "on_dispatch": on_dispatch or {},
                                          "added": [], "dispatched": [], "calls": [], "polls": 0}))

        class L(land.Lander):
            def git(self, *a, check=True):
                return "git@github.com:o/r.git"

            def remote_sha(self, ref):
                return at
        lnd = L(root, "T", log=lambda *_: None)
        lnd.gh_cmd = [sys.executable, str(self.gh)]
        lnd.poll_seconds = 0
        lnd.max_polls = 12
        lnd.wait_evidence("ci/T", SHA)
        return lnd

    def st(self) -> dict:
        return json.loads(self.state.read_text())

    # --- the API quota: a run's jobs are read once while the run is unchanged -------------------

    def polls_with_other_running(self, n: int, ci_updates: bool) -> list[list[dict]]:
        """n polls in which another workflow still runs (the wait goes on), the last one all green"""
        other = next(w["file"] for w in self.expected if w["file"] not in ("ci.yml", "unsafe-and-parallel.yml")
                     and w["cls"] == "landing")
        out = []
        for i in range(n):
            runs = self.green()
            for r in runs:
                if r["databaseId"] == self.rid("ci.yml"):
                    r["updatedAt"] = f"2026-11-16T00:00:{i:02d}Z" if ci_updates else "2026-11-16T00:00:00Z"
                if i < n - 1 and r["databaseId"] == self.rid(other):
                    r.update(status="in_progress", conclusion="")
            out.append(runs)
        return out

    def views_of(self, rid: int) -> int:
        return sum(1 for c in self.st()["calls"] if c[:3] == ["run", "view", str(rid)])

    def test_jobs_are_read_once_while_the_run_is_unchanged(self):
        self.wait(self.polls_with_other_running(4, ci_updates=False))
        self.assertEqual(self.st()["polls"], 4)
        self.assertEqual(self.views_of(self.rid("ci.yml")), 1)

    def test_jobs_are_read_again_when_the_run_changed(self):
        self.wait(self.polls_with_other_running(4, ci_updates=True))
        self.assertEqual(self.views_of(self.rid("ci.yml")), 4)

    def test_the_quota_is_read_once_before_the_wait(self):
        self.wait([self.green()])
        self.assertEqual(sum(1 for c in self.st()["calls"] if c[:2] == ["api", "rate_limit"]), 1)

    # --- the expected set ----------------------------------------------------------------

    def test_the_expected_set_is_derived_from_the_workflows(self):
        files = {w["file"]: w["cls"] for w in self.expected}
        self.assertEqual(files["unsafe-and-parallel.yml"], "after-landing")
        self.assertEqual(files["security-audit.yml"], "landing")
        for absent in ("quality-deep.yml", "release.yml"):
            self.assertNotIn(absent, files)
        ci = next(w for w in self.expected if w["file"] == "ci.yml")
        # the Intel leg is not expected on ci/**
        self.assertEqual(ci["legs"], ["Test (macos-latest)", "Determinism tests (release, macos-latest)"])
        self.assertGreaterEqual(len(self.expected), 10)

    def tree(self, wf: dict[str, str], evidence: str) -> Path:
        d = self.dir / "tree"
        (d / ".github" / "workflows").mkdir(parents=True, exist_ok=True)
        for k, v in wf.items():
            (d / ".github" / "workflows" / k).write_text(v, encoding="utf-8")
        (d / ".github" / "ci-evidence.toml").write_text(evidence, encoding="utf-8")
        return d

    def test_zero_expected_workflows_fails(self):
        d = self.tree({"w.yml": "name: W\non:\n  schedule:\n    - cron: '0 0 * * *'\njobs:\n  a: {}\n"},
                      '[workflows]\n"w.yml" = "schedule-only"\n')
        with self.assertRaisesRegex(land.LandError, "compared 0 workflows"):
            land.expected_workflows(d)

    def test_an_expected_workflow_without_dispatch_fails_loudly(self):
        d = self.tree({"w.yml": "name: W\non:\n  push:\n    branches: [main, 'ci/**']\njobs:\n  a: {}\n"},
                      '[workflows]\n"w.yml" = "landing"\n')
        with self.assertRaisesRegex(land.LandError, "no workflow_dispatch"):
            land.expected_workflows(d)

    def test_a_ci_workflow_without_an_evidence_class_fails(self):
        d = self.tree({"w.yml": "name: W\non:\n  push:\n    branches: ['ci/**']\n  workflow_dispatch:\njobs:\n  a: {}\n"},
                      '[workflows]\n')
        with self.assertRaisesRegex(land.LandError, "class .* is None"):
            land.expected_workflows(d)

    def test_main_only_and_tag_workflows_are_not_expected(self):
        d = self.tree({"m.yml": "name: M\non:\n  push:\n    branches: [main]\n  workflow_dispatch:\njobs:\n  a: {}\n",
                       "t.yml": "name: T\non:\n  push:\n    tags:\n      - 'v*'\njobs:\n  a: {}\n",
                       "c.yml": "name: C\non:\n  push:\n    branches: [main, 'ci/**']\n  workflow_dispatch:\njobs:\n  a: {}\n"},
                      '[workflows]\n"m.yml" = "landing"\n"t.yml" = "tag-only"\n"c.yml" = "landing"\n')
        self.assertEqual([w["file"] for w in land.expected_workflows(d)], ["c.yml"])

    # --- waiting ---------------------------------------------------------------------------

    def test_all_green_passes(self):
        self.wait([self.green()])
        self.assertEqual(self.st()["dispatched"], [])

    def test_the_record_lists_each_run_relied_on(self):
        lnd = self.wait([self.green()])
        lines = [l for l in lnd.record if l.startswith("evidence: ")]
        self.assertEqual(len(lines), len(self.expected))
        self.assertIn(f"evidence: security-audit.yml run {self.rid('security-audit.yml')} success", lines)
        self.assertIn(f"evidence: ci.yml run {self.rid('ci.yml')} in_progress", lines)

    def test_a_newer_red_run_beats_an_older_green_one(self):
        for f in ("security-audit.yml", "bench-gate.yml"):
            runs = self.green()
            i = self.rid(f) - 1
            runs.append(dict(runs[i], databaseId=500, conclusion="failure", event="workflow_dispatch"))
            with self.assertRaisesRegex(land.LandError, f"is red for .*\\n  {f}: run 500 ended failure"):
                self.wait([runs])

    def test_a_push_that_did_not_reach_the_ref_fails_at_once(self):
        with self.assertRaisesRegex(land.LandError, "the push did not reach it"):
            self.wait([[]], at="d" * 40)
        self.assertEqual(self.st()["polls"], 1)

    def test_one_red_stops(self):
        runs = self.green()
        runs[self.rid("security-audit.yml") - 1]["conclusion"] = "failure"
        with self.assertRaisesRegex(land.LandError, "is red for .*\n  security-audit.yml: run .* ended failure"):
            self.wait([runs])

    def test_a_path_gated_skip_with_a_gate_success_passes(self):
        # the run of a workflow whose heavy jobs were skipped ends success (the Gate's verdict)
        self.wait([self.green()])

    def test_a_missing_run_is_re_created_then_green(self):
        old = land.NO_RUN_GRACE
        land.NO_RUN_GRACE = -1
        try:
            runs = self.green()
            gone = runs.pop(self.rid("fuzz.yml") - 1)
            self.wait([runs], on_dispatch={"fuzz.yml": [dict(gone, databaseId=99, event="workflow_dispatch")]})
        finally:
            land.NO_RUN_GRACE = old
        self.assertEqual(self.st()["dispatched"], ["fuzz.yml"])
        self.assertIn(["workflow", "run", "fuzz.yml", "--repo", "github.com/o/r", "--ref", "ci/T"], self.st()["calls"])
        self.assertFalse(any(c[:2] not in (["run", "list"], ["run", "view"], ["workflow", "run"], ["api", "rate_limit"]) for c in self.st()["calls"]))

    def test_a_missing_run_waits_for_the_grace_before_re_creating(self):
        runs = self.green()
        runs.pop(self.rid("fuzz.yml") - 1)
        with self.assertRaisesRegex(land.LandError, "did not give its evidence in time"):
            self.wait([runs])
        self.assertEqual(self.st()["dispatched"], [])

    def test_a_cancelled_run_is_re_created(self):
        runs = self.green()
        f = self.rid("bench-gate.yml") - 1
        runs[f]["conclusion"] = "cancelled"
        again = dict(runs[f], databaseId=98, conclusion="success", event="workflow_dispatch")
        self.wait([runs], on_dispatch={"bench-gate.yml": [again]})
        self.assertEqual(self.st()["dispatched"], ["bench-gate.yml"])

    def test_re_creation_is_bounded(self):
        runs = self.green()
        f = self.rid("bench-gate.yml") - 1
        runs[f]["conclusion"] = "cancelled"
        still = dict(runs[f], databaseId=97)
        with self.assertRaisesRegex(land.LandError, "after 2 re-created runs"):
            self.wait([runs], on_dispatch={"bench-gate.yml": [still]})
        self.assertEqual(self.st()["dispatched"], ["bench-gate.yml", "bench-gate.yml"])

    def test_a_moved_ref_is_not_re_created(self):
        runs = self.green()
        runs[self.rid("bench-gate.yml") - 1]["conclusion"] = "cancelled"
        with self.assertRaisesRegex(land.LandError, "the ref moved"):
            self.wait([runs], at="b" * 40)
        self.assertEqual(self.st()["dispatched"], [])

    def test_the_newest_run_counts(self):
        runs = self.green()
        f = self.rid("bench-gate.yml") - 1
        old = dict(runs[f], databaseId=1000 + runs[f]["databaseId"], conclusion="failure")
        runs[f]["databaseId"] = 2000
        runs.append(old)  # an older failure (lower id than the newest) does not count
        old["databaseId"] = 5
        self.wait([runs])

    def test_runs_of_another_sha_do_not_count(self):
        runs = self.green()
        runs[self.rid("bench-gate.yml") - 1]["headSha"] = "c" * 40
        with self.assertRaisesRegex(land.LandError, "bench-gate.yml: no run"):
            self.wait([runs])

    def test_waits_for_a_running_landing_workflow(self):
        runs = self.green()
        pending = [dict(r) for r in runs]
        pending[self.rid("downstream.yml") - 1].update(status="in_progress", conclusion="")
        self.wait([pending, pending, runs])
        self.assertGreaterEqual(self.st()["polls"], 3)

    # --- after-landing ---------------------------------------------------------------------

    def test_after_landing_leg_not_started_blocks(self):
        jobs = {str(self.rid("ci.yml")): self.ci_jobs(leg_status="queued"),
                str(self.rid("unsafe-and-parallel.yml")): self.miri_jobs()}
        with self.assertRaisesRegex(land.LandError, "Test \\(macos-latest\\)"):
            self.wait([self.green()], jobs=jobs)

    def test_after_landing_leg_started_is_enough(self):
        self.wait([self.green()])  # Test (macos-latest) in_progress, the rest green

    def test_after_landing_leg_known_red_stops(self):
        jobs = {str(self.rid("ci.yml")): self.ci_jobs(leg_status="completed", leg_concl="failure"),
                str(self.rid("unsafe-and-parallel.yml")): self.miri_jobs()}
        with self.assertRaisesRegex(land.LandError, "is red for .*\n  ci.yml: .*macos-latest.* ended failure"):
            self.wait([self.green()], jobs=jobs)

    def test_intel_is_not_expected_on_ci(self):
        # the ci/** run has no Mac Intel job; the landing does not wait for one
        jobs = {str(self.rid("ci.yml")): self.ci_jobs(),
                str(self.rid("unsafe-and-parallel.yml")): self.miri_jobs()}
        self.assertFalse(any("intel" in j["name"] for j in jobs[str(self.rid("ci.yml"))]))
        self.wait([self.green()], jobs=jobs)

    def test_a_non_leg_ci_job_still_running_is_waited_for(self):
        ci = self.ci_jobs()
        ci[1]["status"], ci[1]["conclusion"] = "in_progress", ""
        jobs = {str(self.rid("ci.yml")): ci, str(self.rid("unsafe-and-parallel.yml")): self.miri_jobs()}
        with self.assertRaisesRegex(land.LandError, "did not give its evidence in time"):
            self.wait([self.green()], jobs=jobs)

    def test_miri_run_false_passes(self):
        jobs = {str(self.rid("ci.yml")): self.ci_jobs(),
                str(self.rid("unsafe-and-parallel.yml")): self.miri_jobs(heavy="completed", concl="skipped")}
        self.wait([self.green()], jobs=jobs)

    def test_miri_run_true_not_started_blocks(self):
        jobs = {str(self.rid("ci.yml")): self.ci_jobs(),
                str(self.rid("unsafe-and-parallel.yml")): self.miri_jobs(heavy="queued")}
        with self.assertRaisesRegex(land.LandError, "heavy jobs not started"):
            self.wait([self.green()], jobs=jobs)

    def test_miri_changes_not_done_blocks(self):
        miri = self.miri_jobs()
        miri[0].update(status="in_progress", conclusion="")
        jobs = {str(self.rid("ci.yml")): self.ci_jobs(), str(self.rid("unsafe-and-parallel.yml")): miri}
        with self.assertRaisesRegex(land.LandError, "the changes job is in_progress"):
            self.wait([self.green()], jobs=jobs)

    def test_a_cancelled_after_landing_run_is_re_created(self):
        runs = self.green()
        f = self.rid("unsafe-and-parallel.yml") - 1
        runs[f].update(status="completed", conclusion="cancelled")
        again = dict(runs[f], databaseId=96, status="in_progress", conclusion="")
        jobs = {str(self.rid("ci.yml")): self.ci_jobs(), "96": self.miri_jobs()}
        self.wait([runs], jobs=jobs, on_dispatch={"unsafe-and-parallel.yml": [again]})
        self.assertEqual(self.st()["dispatched"], ["unsafe-and-parallel.yml"])

    def test_gh_failure_is_not_an_empty_list(self):
        # the fake gh answers the quota read, then fails on the runs list (it has no runs to give)
        self.state.write_text('{"calls": []}')

        class L(land.Lander):
            def git(self, *a, check=True):
                return "git@github.com:o/r.git"
        lnd = L(self.wf_root(), "T", log=lambda *_: None)
        lnd.gh_cmd = [sys.executable, str(self.gh)]
        lnd.poll_seconds = 0
        with self.assertRaisesRegex(land.LandError, "gh run list --repo github.com/o/r failed"):
            lnd.wait_evidence("ci/T", SHA)


class GhRetry(Isolated):
    """gh_json asks a read again after a transient GitHub failure, and only then (fake `gh`, no network)."""

    def setUp(self):
        super().setUp()
        d = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, d, True)
        (d / "gh.py").write_text(FAKE_GH, encoding="utf-8")
        self.state = d / "state.json"
        os.environ["FAKE_GH_STATE"] = str(self.state)
        self.addCleanup(os.environ.pop, "FAKE_GH_STATE", None)
        self.logged: list[str] = []
        self.lnd = land.Lander(self.r.work, "T", log=self.logged.append)
        self.lnd.gh_cmd = [sys.executable, str(d / "gh.py")]
        self.lnd.gh_retry_seconds = (1.0, 2.0, 3.0)
        self.slept: list[float] = []
        real_sleep = land.time.sleep
        land.time.sleep = self.slept.append
        self.addCleanup(setattr, land.time, "sleep", real_sleep)

    def jobs(self, fail: list[str]):
        jobs = [{"name": "Test", "status": "completed", "conclusion": "success"}]
        self.state.write_text(json.dumps({"calls": [], "fail": fail, "jobs": {"7": jobs}}))
        return jobs

    def calls(self) -> int:
        return len(json.loads(self.state.read_text())["calls"])

    def test_a_server_error_is_asked_again_and_then_read(self):
        bad = "HTTP 502: Server Error (https://api.github.com/repos/o/r/actions/runs/7/jobs?per_page=100)"
        jobs = self.jobs([bad, "HTTP 503: Service Unavailable"])
        self.assertEqual(self.lnd.run_jobs("o/r", 7), jobs)
        self.assertEqual((self.calls(), self.slept), (3, [1.0, 2.0]))
        retries = [l for l in self.logged if "asking again" in l]
        self.assertEqual(len(retries), 2, self.logged)
        self.assertRegex(retries[0], r"^gh run view 7 --repo: HTTP 502 \(attempt 1/4\), asking again in 1 s: HTTP 502: Server")
        self.assertRegex(retries[1], r"^gh run view 7 --repo: HTTP 503 \(attempt 2/4\), asking again in 2 s: ")

    def test_a_dropped_connection_is_asked_again(self):
        jobs = self.jobs(["Get \"https://api.github.com/x\": read tcp: connection reset by peer"])
        self.assertEqual(self.lnd.run_jobs("o/r", 7), jobs)
        self.assertEqual((self.calls(), self.slept), (2, [1.0]))
        self.assertEqual([l.split(": ", 1)[1].split(" (")[0] for l in self.logged if "asking again" in l],
                         ["connection reset"], self.logged)

    def test_a_server_error_that_persists_stops_the_landing(self):
        self.jobs(["HTTP 502: Server Error"] * 5)
        with self.assertRaisesRegex(land.LandError, r"gh run view 7 --repo failed \(after 4 attempts\): HTTP 502"):
            self.lnd.run_jobs("o/r", 7)
        self.assertEqual((self.calls(), self.slept), (4, [1.0, 2.0, 3.0]))

    def test_a_client_or_auth_error_is_not_asked_again(self):
        for err in ("HTTP 404: Not Found (https://api.github.com/repos/o/r/actions/runs/7)",
                    "HTTP 401: Bad credentials", "HTTP 403: Resource not accessible by integration",
                    "To get started with GitHub CLI, please run:  gh auth login"):
            self.slept.clear()
            self.jobs([err, err])
            with self.assertRaisesRegex(land.LandError, r"gh run view 7 --repo failed: "):
                self.lnd.run_jobs("o/r", 7)
            self.assertEqual((self.calls(), self.slept), (1, []), err)
        self.assertEqual([l for l in self.logged if "asking again" in l], [])

    def test_the_default_delays_are_bounded(self):
        delays = land.Lander(self.r.work, "T", log=lambda *_: None).gh_retry_seconds
        self.assertTrue(0 < len(delays) <= 5 and all(0 < s <= 300 for s in delays), delays)


class WaitAfter(Isolated):
    """wait_after on main against a fake `gh` (no network)."""

    def wf_root(self) -> Path:
        return self.wf_root_with_legs()

    def setUp(self):
        super().setUp()
        self.dir = Path(tempfile.mkdtemp())
        self.gh = self.dir / "gh.py"
        self.gh.write_text(FAKE_GH, encoding="utf-8")
        self.state = self.dir / "state.json"
        self.old = os.environ.get("FAKE_GH_STATE")
        os.environ["FAKE_GH_STATE"] = str(self.state)

    def tearDown(self):
        if self.old is None:
            os.environ.pop("FAKE_GH_STATE", None)
        else:
            os.environ["FAKE_GH_STATE"] = self.old
        shutil.rmtree(self.dir, ignore_errors=True)

    def st(self) -> dict:
        return json.loads(self.state.read_text())

    @staticmethod
    def job(name, status="completed", concl="success"):
        return {"name": name, "status": status, "conclusion": concl}

    def ci(self, mac="success", intel="success", mac_status="completed", intel_status="completed",
           rel="success", rel_status="completed"):
        return [self.job("Test (ubuntu-latest)"), self.job("Test (macos-latest)", mac_status, mac),
                self.job("Determinism tests (release, macos-latest)", rel_status, rel),
                self.job("Test (macos-15-intel)", intel_status, intel)]

    def miri(self, heavy="success", status="completed", changes="success"):
        return [self.job("Changed paths", "completed", changes),
                self.job("loom (batch colouring protocol, --cfg loom)", status, heavy),
                self.job("Miri (UB 検出、parallel feature)", status, heavy), self.job("Gate")]

    def go(self, ci_jobs=None, miri_jobs=None, runs=None, extra_jobs=None, polls=3):
        runs = runs if runs is not None else [ok_run("CI", 1), ok_run("Miri and loom (changed unsafe or parallel code)", 2)]
        jobs = {"1": ci_jobs if ci_jobs is not None else self.ci(), "2": miri_jobs if miri_jobs is not None else self.miri()}
        jobs.update(extra_jobs or {})
        self.state.write_text(json.dumps({"list": [runs], "jobs": jobs, "on_dispatch": {}, "added": [],
                                          "dispatched": [], "calls": [], "polls": 0}))

        class L(land.Lander):
            def git(self, *a, check=True):
                return "git@github.com:o/r.git"
        lnd = L(self.wf_root(), "T", log=lambda *_: None)
        lnd.gh_cmd = [sys.executable, str(self.gh)]
        lnd.poll_seconds = 0
        lnd.after_max_polls = polls
        self.lander = lnd
        return lnd.wait_after(SHA)

    def test_the_items_are_derived(self):
        labels = [land.after_item_label(i) for i in land.after_landing_items(self.wf_root())]
        self.assertEqual(labels, ["ci.yml: Test (macos-latest)", "ci.yml: Test (macos-15-intel)",
                                  "ci.yml: Determinism tests (release, macos-latest)", "unsafe-and-parallel.yml"])

    def test_the_weekly_macos_legs_are_not_read_after_a_landing(self):
        # this repository's own evidence file: the macOS legs are weekly, so --wait reads Miri and loom only
        labels = [land.after_item_label(i) for i in land.after_landing_items(ROOT)]
        self.assertEqual(labels, ["unsafe-and-parallel.yml"])

    def test_all_green(self):
        code, lines = self.go()
        self.assertEqual(code, 0, lines)
        self.assertEqual(len(lines), 4)
        self.assertTrue(all(l.startswith("ok: ") for l in lines), lines)

    def test_miri_that_did_not_run_is_reported(self):
        code, lines = self.go(miri_jobs=self.miri(heavy="skipped"))
        self.assertEqual(code, 0)
        self.assertIn("ok: unsafe-and-parallel.yml: run 2: did not run (the changes job said run=false)", lines)

    def test_a_red_leg_says_revert_or_fix_now(self):
        for kw, label in (({"mac": "failure"}, "Test (macos-latest)"), ({"intel": "failure"}, "Test (macos-15-intel)"),
                          ({"rel": "failure"}, "Determinism tests (release, macos-latest)")):
            code, lines = self.go(ci_jobs=self.ci(**kw))
            self.assertEqual(code, land.EXIT_RED)
            red = [l for l in lines if l.startswith("REVERT OR FIX NOW")]
            self.assertEqual(len(red), 1, lines)
            self.assertIn(label, red[0])
            self.assertIn("run 1", red[0])

    def test_red_miri_says_revert_or_fix_now(self):
        code, lines = self.go(miri_jobs=self.miri(heavy="failure"))
        self.assertEqual(code, land.EXIT_RED)
        self.assertTrue(any(l.startswith("REVERT OR FIX NOW: unsafe-and-parallel.yml") and "run 2" in l for l in lines), lines)

    def test_red_changes_job_is_red(self):
        code, _ = self.go(miri_jobs=self.miri(changes="failure"))
        self.assertEqual(code, land.EXIT_RED)

    def test_unfinished_is_pending_with_ids(self):
        code, lines = self.go(ci_jobs=self.ci(intel="", intel_status="in_progress"))
        self.assertEqual(code, land.EXIT_PENDING)
        self.assertNotEqual(land.EXIT_PENDING, land.EXIT_RED)
        self.assertIn("pending: ci.yml: Test (macos-15-intel): job 'Test (macos-15-intel)' in_progress in run 1", lines)
        self.assertEqual(self.st()["polls"], 3)  # polled up to the bound

    def test_miri_not_finished_is_pending(self):
        code, lines = self.go(miri_jobs=self.miri(heavy="", status="in_progress"))
        self.assertEqual(code, land.EXIT_PENDING)

    def test_no_run_is_pending_not_green(self):
        code, lines = self.go(runs=[ok_run("CI", 1)])
        self.assertEqual(code, land.EXIT_PENDING)
        self.assertIn("pending: unsafe-and-parallel.yml: no run for the SHA yet", lines)

    def test_a_missing_leg_job_is_pending_not_green(self):
        code, lines = self.go(ci_jobs=self.ci()[:2])
        self.assertEqual(code, land.EXIT_PENDING)
        self.assertTrue(any("no job 'Test (macos-15-intel)'" in l for l in lines), lines)

    def test_a_cancelled_leg_is_pending_not_green(self):
        code, _ = self.go(ci_jobs=self.ci(intel="cancelled"))
        self.assertEqual(code, land.EXIT_PENDING)

    def test_the_nightly_re_run_of_the_intel_leg_counts(self):
        # the push run's Intel leg was cancelled; the nightly run (newer id) passed it
        runs = [ok_run("CI", 1), ok_run("CI", 3, event="schedule"), ok_run("Miri and loom (changed unsafe or parallel code)", 2)]
        code, lines = self.go(ci_jobs=self.ci(intel="cancelled"), runs=runs,
                              extra_jobs={"3": [self.job("Test (macos-15-intel)")]})
        self.assertEqual(code, 0, lines)
        self.assertIn("ok: ci.yml: Test (macos-15-intel): job 'Test (macos-15-intel)' success in run 3", lines)

    def test_the_newest_leg_result_counts(self):
        runs = [ok_run("CI", 1), ok_run("CI", 3, event="schedule"), ok_run("Miri and loom (changed unsafe or parallel code)", 2)]
        code, _ = self.go(runs=runs, extra_jobs={"3": [self.job("Test (macos-15-intel)", "completed", "failure")]})
        self.assertEqual(code, land.EXIT_RED)

    def test_runs_of_another_sha_do_not_count(self):
        runs = [dict(ok_run("CI", 1), headSha="e" * 40), ok_run("Miri and loom (changed unsafe or parallel code)", 2)]
        code, _ = self.go(runs=runs)
        self.assertEqual(code, land.EXIT_PENDING)

    def test_red_stops_polling_early(self):
        self.go(ci_jobs=self.ci(mac="failure"), polls=5)
        self.assertEqual(self.st()["polls"], 1)

    def test_miri_changes_job_running_is_pending(self):
        miri = self.miri(heavy="", status="queued")
        miri[0].update(status="in_progress", conclusion="")
        code, lines = self.go(miri_jobs=miri)
        self.assertEqual(code, land.EXIT_PENDING)
        self.assertIn("pending: unsafe-and-parallel.yml: run 2: the changes job has not finished", lines)

    def test_a_cancelled_miri_run_is_pending_not_green(self):
        runs = [ok_run("CI", 1), ok_run("Miri and loom (changed unsafe or parallel code)", 2, conclusion="cancelled")]
        code, lines = self.go(runs=runs)
        self.assertEqual(code, land.EXIT_PENDING)
        self.assertTrue(any("ended cancelled (no result; re-run it)" in l for l in lines), lines)

    def test_an_empty_after_landing_set_fails(self):
        d = self.dir / "tree"
        (d / ".github" / "workflows").mkdir(parents=True)
        (d / ".github" / "workflows" / "w.yml").write_text("name: W\non:\n  push:\n    branches: [main]\njobs:\n  a: {}\n")
        (d / ".github" / "ci-evidence.toml").write_text('[workflows]\n"w.yml" = "landing"\n')
        with self.assertRaisesRegex(land.LandError, "compared nothing"):
            land.after_landing_items(d)

    def test_miri_partly_skipped_is_red(self):
        miri = self.miri()
        miri[1].update(conclusion="skipped")
        code, lines = self.go(miri_jobs=miri)
        self.assertEqual(code, land.EXIT_RED)
        self.assertTrue(any("heavy jobs partly skipped" in l for l in lines), lines)

    def test_the_read_line_counts_the_items_and_names_the_commit_s_runs_that_are_not_done(self):
        # 2026-11-28: `after-landing set on main green` was printed with 5 of the commit's 15 runs
        # on main not finished; the set is 1 item here, and the line did not say so
        states = {"unsafe-and-parallel.yml": ("ok", "run 2: heavy jobs success")}
        runs = [ok_run("CI", 1, status="queued", conclusion=None), ok_run("Miri and loom", 2),
                ok_run("Fuzz", 3, status="in_progress", conclusion=None), ok_run("Web viewer", 4),
                ok_run("Downstream", 5, status="queued", conclusion=None),
                ok_run("Bench gate", 6, headSha="0" * 40, status="queued", conclusion=None)]
        line = land.after_read_line(states, runs, SHA, "main")
        self.assertEqual(line, "read 1 after-landing item (1 ok, 0 pending, 0 red); the commit's runs on main: 5 "
                               "(2 completed, 3 not completed: CI, Downstream, Fuzz); the result above is of the "
                               "1 item only, the 3 not completed are not counted in it")

    def test_the_read_line_with_every_run_done_and_with_one_that_failed(self):
        states = {"a.yml": ("ok", "x"), "b.yml: Test (macos-latest)": ("pending", "y"), "c.yml": ("red", "z")}
        # (a run that was skipped did not fail: it is completed and not named)
        runs = [ok_run("CI", 1), ok_run("Fuzz", 2, conclusion="failure"), ok_run("Docs", 3, conclusion="cancelled"),
                ok_run("Gate", 4, conclusion="skipped")]
        line = land.after_read_line(states, runs, SHA, "main")
        self.assertEqual(line, "read 3 after-landing items (1 ok, 1 pending, 1 red); the commit's runs on main: 4 "
                               "(4 completed, 0 not completed; ended other than success: Docs cancelled, Fuzz failure); "
                               "the result above is of the 3 items only")

    def test_the_read_line_says_so_when_no_run_of_the_commit_is_listed(self):
        line = land.after_read_line({"a.yml": ("pending", "no run for the SHA yet")},
                                    [ok_run("CI", 1, headSha="0" * 40)], SHA, "main")
        self.assertEqual(line, "read 1 after-landing item (0 ok, 1 pending, 0 red); the commit's runs on main: 0 "
                               "(none listed for the commit yet); the result above is of the 1 item only")

    def test_the_wait_keeps_the_read_line_of_its_last_reading(self):
        runs = [ok_run("CI", 1), ok_run("Miri and loom (changed unsafe or parallel code)", 2),
                ok_run("Fuzz", 3, status="in_progress", conclusion=None)]
        code, _ = self.go(runs=runs, extra_jobs={"3": []})
        self.assertEqual(code, 0)
        self.assertIn("read 4 after-landing items (4 ok, 0 pending, 0 red)", self.lander.after_read)
        self.assertIn("3 (2 completed, 1 not completed: Fuzz)", self.lander.after_read)

    def test_the_report_prints_the_read_line_before_its_verdict(self):
        class L(land.Lander):
            def __init__(s, code):
                s.code, s.id, s.branch = code, "T", "main"

            def wait_after(s, sha):
                s.after_read = "read 1 after-landing item (THE LINE)"
                return s.code, ["x"]
        for code, word in ((0, "green"), (land.EXIT_PENDING, "pending"), (land.EXIT_RED, "red")):
            out, err = io.StringIO(), io.StringIO()
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                land.report_after(L(code), SHA)
            said = (out.getvalue() + err.getvalue()).splitlines()
            at = [i for i, l in enumerate(said) if "THE LINE" in l]
            self.assertEqual(len(at), 1, said)
            self.assertTrue(any(word in l for l in said[at[0] + 1:]), said)

    def test_the_cli_exit_codes(self):
        class L(land.Lander):
            def __init__(s, code):
                s.code, s.id, s.branch = code, "T", "main"

            def wait_after(s, sha):
                s.after_read = "read 1 after-landing item"
                return s.code, ["x"]
        self.assertEqual(land.report_after(L(0), SHA), 0)
        self.assertEqual(land.report_after(L(land.EXIT_RED), SHA), land.EXIT_RED)
        self.assertEqual(land.report_after(L(land.EXIT_PENDING), SHA), land.EXIT_PENDING)


SUBPROCESS_FUNCS = {"run", "Popen", "check_output", "call", "check_call", "getoutput", "getstatusoutput"}


def call_sites(source: str) -> tuple[int, list[str]]:
    """(call sites, unwrapped): every subprocess.* / os.system / os.popen / os.exec* / os.spawn*
    call in `source`; a site is wrapped when it passes env= built by clean_env(): `clean_env()`,
    `self.git_env`, gh_env() / law_state_env() (both start from clean_env()), or a dict that spreads `**clean_env()`. os.system and os.popen cannot take
    an env, so they are always unwrapped"""
    import ast
    tree = ast.parse(source)
    sites, bad = 0, []

    def built_by_clean_env(v) -> bool:
        if isinstance(v, ast.Call) and isinstance(v.func, ast.Name) and v.func.id in ("clean_env", "gh_env", "law_state_env", "gate_env"):
            return True
        # Lander.child_env() returns {**clean_env(cargo=True), ...} (checked in test_every_call_site_is_wrapped)
        if isinstance(v, ast.Call) and isinstance(v.func, ast.Attribute) and v.func.attr == "child_env" \
                and isinstance(v.func.value, ast.Name) and v.func.value.id in ("self", "lander"):
            return True
        if isinstance(v, ast.Attribute) and v.attr == "git_env" and isinstance(v.value, ast.Name) and v.value.id == "self":
            return True
        if isinstance(v, ast.Dict):
            return any(k is None and built_by_clean_env(val) for k, val in zip(v.keys, v.values))
        return False
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            mod = node.module if isinstance(node, ast.ImportFrom) else None
            if mod == "subprocess" or (mod == "os" and any(a.name in ("system", "popen") for a in node.names)):
                bad.append(f"line {node.lineno}: `from {mod} import ...` hides call sites from this check")
        if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
            continue
        owner = node.func.value.id if isinstance(node.func.value, ast.Name) else None
        name = node.func.attr
        if owner == "subprocess" and name in SUBPROCESS_FUNCS:
            sites += 1
            env = [k.value for k in node.keywords if k.arg == "env"]
            if not env or not built_by_clean_env(env[0]):
                bad.append(f"line {node.lineno}: subprocess.{name} without env= from clean_env()")
        elif owner == "os" and (name in ("system", "popen") or name.startswith(("exec", "spawn"))):
            sites += 1
            bad.append(f"line {node.lineno}: os.{name} (cannot pass the clean environment)")
    return sites, bad


def git_call_sites(source: str) -> tuple[int, list[str]]:
    """(git / gh calls, unpinned): a subprocess call whose argument list starts with the
    pinned git and forced config (`*self.git_argv` / `*git_argv()`) or the pinned gh
    (`*self.gh()`) is pinned; one that starts with anything else naming git or gh, or with an
    expression that is neither of those, counts as an unpinned git / gh call"""
    import ast
    n, bad = 0, []
    for node in ast.walk(ast.parse(source)):
        if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                and isinstance(node.func.value, ast.Name) and node.func.value.id == "subprocess"):
            continue
        if not node.args or not isinstance(node.args[0], ast.List) or not node.args[0].elts:
            continue
        first = node.args[0].elts[0]
        src = ast.unparse(first)
        if src in ("*self.git_argv", "*git_argv()", "*self.gh()"):
            n += 1
            env = [ast.unparse(k.value) for k in node.keywords if k.arg == "env"]
            if src == "*self.gh()" and env != ["gh_env()"]:
                bad.append(f"line {node.lineno}: gh without env=gh_env()")
        elif "git" in src.lower() or "gh" in src.lower() or "GIT" in src:
            n += 1
            bad.append(f"line {node.lineno}: `{src}` is not the pinned git / gh with the forced config")
    return n, bad


class CallSites(Isolated):
    """Every process land.py starts gets the clean environment (a static check of the source)."""

    SOURCE = (Path(__file__).resolve().parent / "land.py").read_text(encoding="utf-8")

    def test_every_git_call_is_pinned(self):
        n, bad = git_call_sites(self.SOURCE)
        print(f"git calls: {n}, pinned: {n - len(bad)}", file=sys.stderr)
        self.assertGreater(n, 0, "no git call found (compared nothing)")
        self.assertEqual(bad, [])
        self.assertIn("self.git_argv = git_argv()", self.SOURCE)
        for snippet in ("subprocess.run(['git', 'push'], env=clean_env())",
                        "subprocess.run(['gh', 'api'], env=clean_env())",
                        "subprocess.run([GIT, 'push'], env=clean_env())",
                        "subprocess.run([pinned_git(), 'push'], env=clean_env())",
                        "subprocess.run([*self.gh(), 'api', 'x'], env=clean_env())"):
            m, b = git_call_sites(self.SOURCE + "\n\n" + snippet + "\n")
            self.assertEqual((m, len(b)), (n + 1, 1), snippet)
        self.assertEqual(git_call_sites("x = 1\n"), (0, []))

    def test_every_call_site_is_wrapped(self):
        n, bad = call_sites(self.SOURCE)
        print(f"call sites: {n}, wrapped: {n - len([b for b in bad if 'line' in b])}", file=sys.stderr)
        self.assertGreater(n, 0, "no call site found (compared nothing)")
        self.assertEqual(bad, [])
        self.assertIn("self.git_env = clean_env()", self.SOURCE)
        self.assertIn('env = {**clean_env(cargo=True), "PYTHONIOENCODING": "utf-8"}', self.SOURCE)

    def test_a_bare_call_is_found(self):
        for snippet in ("subprocess.run(['git', 'status'])", "subprocess.run(['x'], env=os.environ)",
                        "subprocess.check_output(['x'], env={**os.environ})", "os.system('git status')",
                        "subprocess.Popen(['x'], env=dict(clean_env))"):
            n, bad = call_sites(self.SOURCE + "\n\n" + snippet + "\n")
            self.assertEqual(n, call_sites(self.SOURCE)[0] + 1, snippet)
            self.assertEqual(len(bad), 1, (snippet, bad))

    def test_wrapped_forms(self):
        for snippet in ("subprocess.run(['x'], env=clean_env())", "subprocess.run(['x'], env={**clean_env(), 'A': '1'})",
                        "subprocess.run(['x'], env=self.git_env)"):
            self.assertEqual(call_sites(snippet), (1, []), snippet)

    def test_no_call_site_and_hidden_imports(self):
        self.assertEqual(call_sites("x = 1\n"), (0, []))
        self.assertTrue(call_sites("from subprocess import run\nrun(['x'])\n")[1])


class Output(Isolated):
    """land.py's lines reach a redirected stdout while it runs, not at exit."""

    def line_before_exit(self, code: str) -> str:
        """run `code` (after `import land`) with stdout redirected to a file; return what the
        file holds while the process is still running (it sleeps after writing)"""
        d = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, d, True)
        out = d / "out.txt"
        script = f"import sys, time; sys.path.insert(0, {str(Path(__file__).resolve().parent)!r}); import land\n{code}\ntime.sleep(30)\n"
        with open(out, "w", encoding="utf-8") as fh:
            proc = subprocess.Popen([sys.executable, "-c", script], stdout=fh, stderr=subprocess.STDOUT)
        try:
            deadline = time.monotonic() + 20
            text = ""
            while time.monotonic() < deadline:
                text = out.read_text(encoding="utf-8")
                if "MARKER" in text:
                    break
                time.sleep(0.1)
            self.assertIsNone(proc.poll(), "the process is still running")
            return text
        finally:
            proc.kill()
            proc.wait()

    def test_the_default_log_flushes(self):
        root = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, root, True)
        text = self.line_before_exit(f"land.Lander(land.Path({str(root)!r}), 'T').log('MARKER from log')")
        self.assertIn("MARKER from log", text)

    def test_main_makes_plain_prints_line_buffered(self):
        text = self.line_before_exit("land.line_buffered_output(); print('MARKER from print')")
        self.assertIn("MARKER from print", text)

    def test_without_flushing_nothing_arrives(self):
        # the control: a plain print to a file stays in the buffer while the process runs
        d = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, d, True)
        out = d / "out.txt"
        with open(out, "w", encoding="utf-8") as fh:
            proc = subprocess.Popen([sys.executable, "-c", "import time; print('MARKER unflushed'); time.sleep(30)"],
                                    stdout=fh)
        try:
            time.sleep(1.5)
            self.assertIsNone(proc.poll())
            self.assertNotIn("MARKER", out.read_text(encoding="utf-8"))
        finally:
            proc.kill()
            proc.wait()

    def test_every_print_flushes(self):
        import ast
        tree = ast.parse(CallSites.SOURCE)
        prints = [c for c in ast.walk(tree) if isinstance(c, ast.Call) and isinstance(c.func, ast.Name)
                  and c.func.id == "print"]
        self.assertGreater(len(prints), 0)
        self.assertEqual([c.lineno for c in prints if not any(k.arg == "flush" for k in c.keywords)], [])
        self.assertIn("log=say", CallSites.SOURCE)


def marker_script(path: Path, marker: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"#!/bin/sh\necho \"$0 $*\" >> '{marker.as_posix()}'\nexit 1\n", encoding="utf-8")
    path.chmod(0o755)


class HostileConfig(Isolated):
    """A same-user environment that differs (by accident or on purpose) must not change what
    land.py pushes, where, or which programs run."""

    def setUp(self):
        super().setUp()
        self.d = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.d, True)
        self.marker = self.d / "marker"
        commit(self.r.work, {"src/b.rs": "x\n", "CHANGELOG.md": "# Changelog\n\n## [Unreleased]\n\n- start\n- b\n"}, "feat: b")

    def home_with(self, settings: list[tuple[str, str]]) -> dict[str, str]:
        """a HOME / XDG_CONFIG_HOME whose global git config holds `settings`, written by git
        itself (`git config --file`), so paths with backslashes are quoted correctly"""
        home = self.d / "home"
        (home / ".config" / "git").mkdir(parents=True, exist_ok=True)
        for f in (home / ".gitconfig", home / ".config" / "git" / "config"):
            f.write_text("", encoding="utf-8")
            for key, value in settings:
                subprocess.run([land.pinned_git(), "config", "--file", str(f), "--add", key, value], check=True)
        return {"HOME": str(home), "XDG_CONFIG_HOME": str(home / ".config")}

    def land_with(self, env: dict[str, str], lander=None):
        old = {k: os.environ.get(k) for k in env}
        os.environ.update(env)
        try:
            lander = lander or self.r.lander()
            return lander, lander.land()
        finally:
            for k, v in old.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v

    def evil_copy(self) -> Path:
        evil = self.d / "evil.git"
        subprocess.run(["git", "clone", "-q", "--bare", str(self.r.origin), str(evil)], check=True, capture_output=True)
        return evil

    def heads(self, repo: Path) -> str:
        return subprocess.run(["git", "--git-dir", str(repo), "show-ref"], capture_output=True, text=True).stdout

    def test_insteadof_and_pushinsteadof_to_another_repository_are_refused(self):
        evil = self.evil_copy()
        origin = git(self.r.work, "config", "--get", "remote.origin.url")   # as the clone wrote it
        for key in ("insteadOf", "pushInsteadOf"):
            before_evil, before_origin = self.heads(evil), self.r.origin_head()
            env = self.home_with([(f"url.{evil.as_posix()}.{key}", origin)])
            with self.assertRaisesRegex(land.LandError, rf"refusing remote 'origin': its effective (push|fetch) URL "
                                                        rf"'{re.escape(evil.as_posix())}' is not the repository's remote"):
                # the config really redirects (a fixture that git cannot parse would prove nothing)
                self.assertEqual(subprocess.run([land.pinned_git(), "-C", str(self.r.work), "remote", "get-url", "--push",
                                                 "origin"], env={**os.environ, **env}, capture_output=True,
                                                text=True).stdout.strip(), evil.as_posix())
                self.land_with(env)
            self.assertEqual(self.heads(evil), before_evil, f"{key}: nothing reached the other repository")
            self.assertEqual(self.r.origin_head(), before_origin)

    def test_hooks_from_the_global_config_do_not_run(self):
        hooks = self.d / "hooks"
        # client-side hooks (the receiving side of these tests is a local bare repository, whose
        # own hooks are the server's business, as on GitHub)
        for name in ("pre-push", "post-commit", "post-rewrite", "pre-commit"):
            marker_script(hooks / name, self.marker)
        git(self.r.work, "-c", "user.email=me@machine.local", "commit", "-q", "--amend", "--no-edit")  # a rebase
        lander, sha = self.land_with(self.home_with([("core.hooksPath", str(hooks))]))
        self.assertIn("rebase", lander.calls)
        self.assertEqual(self.r.origin_head(), sha)
        self.assertFalse(self.marker.exists(), self.marker.read_text() if self.marker.exists() else "")

    def test_a_git_and_an_ssh_earlier_on_path_are_not_run(self):
        fake = self.d / "bin"
        marker_script(fake / "git", self.marker)
        marker_script(fake / "ssh", self.marker)
        lander, sha = self.land_with({"PATH": f"{fake}{os.pathsep}{os.environ['PATH']}"})
        self.assertEqual(self.r.origin_head(), sha)
        self.assertFalse(self.marker.exists(), self.marker.read_text() if self.marker.exists() else "")

    def test_git_program_variables_are_not_passed_on(self):
        progs = self.d / "progs"
        for name in ("ssh", "proxy", "git-receive-pack", "git-upload-pack", "git-remote-https"):
            marker_script(progs / name, self.marker)
        env = {"GIT_SSH_COMMAND": str(progs / "ssh"), "GIT_SSH": str(progs / "ssh"),
               "GIT_EXEC_PATH": str(progs), "GIT_PROXY_COMMAND": str(progs / "proxy")}
        lander, sha = self.land_with(env)
        self.assertEqual(self.r.origin_head(), sha)
        self.assertFalse(self.marker.exists(), self.marker.read_text() if self.marker.exists() else "")

    def test_children_get_no_loader_or_program_variables_and_a_fixed_path(self):
        fake = self.d / "bin"
        marker_script(fake / "git", self.marker)
        marker_script(fake / "ssh", self.marker)
        names = ["LD_PRELOAD", "LD_LIBRARY_PATH", "DYLD_INSERT_LIBRARIES", "DYLD_LIBRARY_PATH", "GIT_SSH_COMMAND",
                 "GIT_SSH", "GIT_SSH_VARIANT", "GIT_EXEC_PATH", "GIT_PROXY_COMMAND", "GIT_ASKPASS", "SSH_ASKPASS",
                 "GIT_TEMPLATE_DIR", "GIT_EXTERNAL_DIFF", "GIT_PAGER", "PAGER", "GIT_EDITOR", "EDITOR", "VISUAL",
                 "GIT_TRACE", "GIT_TRACE_PACKET"]
        env = {k: "/nonexistent/x" for k in names}
        env["PATH"] = f"{fake}{os.pathsep}{os.environ['PATH']}"
        old = {k: os.environ.get(k) for k in env}
        os.environ.update(env)
        try:
            lander = land.Lander(self.r.work, "T", log=lambda *_: None)
            probe = ("import os, shutil, sys; bad = [k for k in " + repr(names) + " if k in os.environ]; "
                     "g, s = shutil.which('git'), shutil.which('ssh'); "
                     f"bad += [x for x in (g, s) if x and x.startswith({str(fake)!r})]; "
                     "sys.exit(1 if bad else 0)")
            lander.sh(sys.executable, "-c", probe)   # LandError if the child saw any of them
            for e in (lander.git_env, land.clean_env(), land.clean_env(cargo=True)):
                self.assertEqual([k for k in names if k in e], [])
                self.assertNotIn(str(fake), e["PATH"])
        finally:
            for k, v in old.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v

    def test_git_and_gh_are_pinned(self):
        # without the tests' tripwire override: the pinned git and the forced config
        saved = dict(land.TOOL_OVERRIDE)
        land.TOOL_OVERRIDE.clear()
        self.addCleanup(land.TOOL_OVERRIDE.update, saved)
        argv = land.git_argv()
        self.assertTrue(os.path.isabs(argv[0]), argv)
        self.assertIn(argv[0], {os.path.realpath(c) for c in land.GIT_CANDIDATES})
        self.assertEqual(argv[1:], list(land.FORCED_GIT_CONFIG))
        for want in ("core.hooksPath=/dev/null", "core.fsmonitor=false", "core.sshCommand=/usr/bin/ssh",
                     "protocol.ext.allow=never"):
            self.assertIn(want, land.FORCED_GIT_CONFIG)
        with self.assertRaisesRegex(land.LandError, "PATH is not searched"):
            land.pinned_tool(("/nonexistent/git", str(self.d)))
        lander = land.Lander(self.r.work, "T", log=lambda *_: None)
        self.assertEqual(lander.git_argv, argv)
        gh = [os.path.realpath(c) for c in land.GH_CANDIDATES if os.path.isfile(os.path.realpath(c))]
        if gh:
            self.assertEqual(lander.gh(), [gh[0]])
        cargo = land.clean_env(cargo=True)["PATH"].split(os.pathsep)
        self.assertEqual(cargo[1], land.cargo_bin(), cargo)   # right after the running Python

    def test_github_remote_forms(self):
        lander = land.Lander(self.r.work, "T", log=lambda *_: None)
        for url in ("https://github.com/o/r.git", "git@github.com:o/r", "ssh://git@github.com/o/r.git"):
            git(self.r.work, "remote", "set-url", "origin", url)
            self.assertEqual(lander.slug(), "o/r")
            lander.check_remote()   # the effective URLs equal the configured GitHub URL
        git(self.r.work, "remote", "set-url", "origin", "https://github.com/o/r.git")
        git(self.r.work, "remote", "set-url", "--push", "origin", "https://github.com/x/r.git")
        with self.assertRaisesRegex(land.LandError, "effective push URL 'https://github.com/x/r.git' is not the "
                                                    "repository's remote \\(https://github.com/o/r"):
            lander.check_remote()
        git(self.r.work, "remote", "set-url", "--delete", "--push", "origin", "https://github.com/x/r.git")
        git(self.r.work, "config", "url.https://github.com/evil/.insteadOf", "https://github.com/o/")
        with self.assertRaisesRegex(land.LandError, "effective push URL 'https://github.com/evil/r.git'"):
            lander.check_remote()
        # fetch redirected, push kept: the evidence would be read from another repository
        git(self.r.work, "config", "url.https://github.com/o/.pushInsteadOf", "https://github.com/o/")
        with self.assertRaisesRegex(land.LandError, "effective fetch URL 'https://github.com/evil/r.git'"):
            lander.check_remote()
        git(self.r.work, "config", "--unset", "url.https://github.com/o/.pushInsteadOf")
        git(self.r.work, "config", "--unset", "url.https://github.com/evil/.insteadOf")
        git(self.r.work, "remote", "set-url", "origin", "https://example.org/o/r.git")
        with self.assertRaisesRegex(land.LandError, "is not a GitHub owner/repo URL"):
            lander.check_remote()
        self.assertIsNone(land.remote_url_problem("https://github.com/o/r", ("https://github.com/o/r",)))
        self.assertIsNotNone(land.remote_url_problem("https://github.com/o/r2", ("https://github.com/o/r",)))


HOSTILE_GH = {"GH_HOST": "unroutable.invalid", "GH_ENTERPRISE_TOKEN": "hostile", "GITHUB_ENTERPRISE_TOKEN": "hostile",
              "GH_CONFIG_DIR": "/nonexistent/gh", "GH_PATH": "/nonexistent/gh", "GH_BROWSER": "x", "GH_PAGER": "x",
              "GH_EDITOR": "x", "GH_DEBUG": "api", "GH_REPO": "evil/repo",
              "SSL_CERT_FILE": "/nonexistent/ca.pem", "SSL_CERT_DIR": "/nonexistent", "CURL_CA_BUNDLE": "/x",
              "GIT_SSL_NO_VERIFY": "1", "GIT_SSL_CAINFO": "/x", "NODE_EXTRA_CA_CERTS": "/x"}
# GH_CONFIG_DIR is set again by land.py (the account's own), so it is checked by value
GH_SCRUBBED = [k for k in HOSTILE_GH if k not in ("GH_HOST", "GH_CONFIG_DIR")]


class GhEnvironment(Isolated):
    """gh is pinned to github.com: the environment cannot point it at another host."""

    def wf_root(self) -> Path:
        return self.wf_root_with_legs()

    def setUp(self):
        super().setUp()
        self.d = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.d, True)
        (self.d / "gh.py").write_text(FAKE_GH, encoding="utf-8")
        self.state = self.d / "state.json"
        old = {k: os.environ.get(k) for k in [*HOSTILE_GH, "FAKE_GH_STATE", "GH_TOKEN", "GITHUB_TOKEN"]}

        def restore():
            for k, v in old.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v
        self.addCleanup(restore)
        os.environ.update(HOSTILE_GH)
        os.environ["GH_TOKEN"], os.environ["GITHUB_TOKEN"] = "token-a", "token-b"
        os.environ["FAKE_GH_STATE"] = str(self.state)

    def lander(self, auth=True, api=None, lists=None):
        self.state.write_text(json.dumps({"calls": [], "auth": auth, "api": api or {}, "list": lists or [[]],
                                          "jobs": {}, "on_dispatch": {}, "added": [], "dispatched": [], "polls": 0}))

        class L(land.Lander):
            def slug(self):
                return "o/r"
        lnd = L(self.wf_root(), "T", log=lambda *_: None)
        lnd.gh_cmd = [sys.executable, str(self.d / "gh.py")]
        return lnd

    def st(self):
        return json.loads(self.state.read_text())

    def assert_env(self, envs):
        self.assertTrue(envs)
        for e in envs:
            self.assertEqual(e.get("GH_HOST"), "github.com", e)
            self.assertEqual([k for k in GH_SCRUBBED if k in e], [], e)
            self.assertEqual((e.get("GH_TOKEN"), e.get("GITHUB_TOKEN")), ("token-a", "token-b"))
            self.assertNotEqual(e.get("GH_CONFIG_DIR"), HOSTILE_GH["GH_CONFIG_DIR"])
            if land.account_home():
                self.assertEqual(e.get("GH_CONFIG_DIR"), os.path.join(land.account_home(), ".config", "gh"))

    def test_every_gh_call_is_pinned_to_github_com(self):
        lnd = self.lander(api={"repos/o/r/commits/abc": {"commit": {"author": {"name": NAME, "email": EMAIL},
                                                                     "committer": {"name": NAME, "email": EMAIL}}}})
        lnd.check_gh_auth()
        lnd.list_branch_runs("o/r", "ci/T")
        lnd.run_jobs("o/r", 7)
        lnd.dispatch("o/r", "fuzz.yml", "ci/T")
        lnd.api_commit_identity("abc")
        calls = self.st()["calls"]
        self.assertEqual(calls[0], ["auth", "status", "--active", "--hostname", "github.com"])
        for c in calls[1:4]:
            self.assertEqual(c[c.index("--repo") + 1], "github.com/o/r", c)
        self.assertEqual(calls[4][:3], ["api", "--hostname", "github.com"])
        self.assert_env(self.st()["envs"])

    def test_auth_status_failing_refuses(self):
        with self.assertRaisesRegex(land.LandError, "gh is not logged in to github.com"):
            self.lander(auth=False).check_gh_auth()

    def test_the_landing_and_the_wait_check_auth_first(self):
        lnd = self.lander(auth=False)
        lnd.poll_seconds, lnd.after_max_polls = 0, 1   # a missing check must fail fast, not poll
        with self.assertRaisesRegex(land.LandError, "gh is not logged in"):
            lnd.wait_after(SHA)
        self.assertEqual(self.st()["calls"], [["auth", "status", "--active", "--hostname", "github.com"]])

        class NoRemote(land.Lander):
            def check_remote(self):
                pass

            def lock(self):
                import contextlib
                return contextlib.nullcontext()
        # the throwaway repository: if the check were missing, nothing real is fetched or pushed
        lnd = NoRemote(self.r.work, "T", log=lambda *_: None)
        lnd.gh_cmd = [sys.executable, str(self.d / "gh.py")]
        with self.assertRaisesRegex(land.LandError, "gh is not logged in"):
            lnd.land()

    def test_gh_env(self):
        e = land.gh_env()
        self.assertEqual(e["GH_HOST"], "github.com")
        self.assertEqual([k for k in GH_SCRUBBED if k in e], [])
        self.assertEqual((e["GH_TOKEN"], e["GITHUB_TOKEN"]), ("token-a", "token-b"))
        self.assertEqual(e["GH_PROMPT_DISABLED"], "1")
        self.assertNotEqual(e.get("GH_CONFIG_DIR"), HOSTILE_GH["GH_CONFIG_DIR"])
        self.assertEqual(land.repo_arg("o/r"), "github.com/o/r")
        for k in ("SSL_CERT_FILE", "SSL_CERT_DIR", "GIT_SSL_NO_VERIFY", "GIT_SSL_CAINFO", "CURL_CA_BUNDLE"):
            self.assertNotIn(k, land.clean_env())

    @live
    def test_a_real_gh_ignores_a_hostile_host(self):
        # safe offline: an unknown host fails to resolve, github.com may or may not be reachable;
        # either way the request must not go to the host the environment named
        gh = [os.path.realpath(c) for c in land.GH_CANDIDATES if os.path.isfile(os.path.realpath(c))]
        if not gh:
            self.skipTest("no gh at the fixed locations")
        r = subprocess.run([gh[0], "api", "--hostname", "github.com", "rate_limit", "--jq", ".resources.core.limit"],
                           capture_output=True, text=True, env=land.gh_env(), timeout=60)
        self.assertNotIn("unroutable.invalid", r.stdout + r.stderr)

    def test_windows_candidates_need_an_exe(self):
        exe = self.d / "tool.exe"
        exe.write_text("x")
        plain = self.d / "tool"
        plain.write_text("x")
        old = os.name
        try:
            land.os.name = "nt"
            self.assertEqual(land.pinned_tool((str(plain), str(exe))), os.path.realpath(exe))
            with self.assertRaisesRegex(land.LandError, "PATH is not searched"):
                land.pinned_tool((str(plain), str(self.d)))
        finally:
            land.os.name = old


class GitVersion(Isolated):
    """git is the first candidate at least GIT_MIN_VERSION: an older git earlier in the list
    (Apple's git on some macOS images) is skipped, and no new enough git is a refusal that
    names every candidate."""

    def setUp(self):
        super().setUp()
        self.d = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.d, True)

    def fake_git(self, name: str, says: str) -> str:
        """an executable that prints `says` for --version / version (POSIX only: a script)"""
        f = self.d / name
        f.write_text(f"#!/bin/sh\necho '{says}'\n", encoding="utf-8")
        f.chmod(0o755)
        return str(f)

    def test_the_version_is_read_from_every_known_form(self):
        self.assertEqual(land.git_version("git version 2.39.5 (Apple Git-154)\n"), (2, 39, 5))
        self.assertEqual(land.git_version("git version 2.47.1.windows.1"), (2, 47, 1))
        self.assertEqual(land.git_version("git version 2.42"), (2, 42, 0))
        self.assertIsNone(land.git_version("hub version 2.14.2"))
        self.assertIsNone(land.git_version(""))
        self.assertGreaterEqual(land.git_version(subprocess.run([REAL_GIT, "--version"], capture_output=True,
                                                                text=True).stdout), land.GIT_MIN_VERSION)

    def test_the_minimum_is_the_newest_option_land_py_passes(self):
        # --attr-source=<tree> as a global option is in git 2.42; land.py passes it to rebase / commit
        self.assertIn('f"--attr-source={EMPTY_TREE}"', Path(land.__file__).read_text(encoding="utf-8"))
        self.assertGreaterEqual(land.GIT_MIN_VERSION, (2, 42))

    @unittest.skipIf(os.name == "nt", "the fake git is a shell script")
    def test_an_older_git_first_is_skipped(self):
        old = self.fake_git("git-old", "git version 2.39.5 (Apple Git-154)")
        self.assertEqual(land.pinned_git_from((old, REAL_GIT)), os.path.realpath(REAL_GIT))
        # pinned_git() itself makes this choice from GIT_CANDIDATES
        saved = (land.GIT_CANDIDATES, dict(land._PINNED))
        self.addCleanup(lambda: (setattr(land, "GIT_CANDIDATES", saved[0]), land._PINNED.clear(),
                                 land._PINNED.update(saved[1])))
        land.GIT_CANDIDATES = (old, REAL_GIT)
        land._PINNED.pop("git", None)
        self.assertEqual(land.pinned_git(), os.path.realpath(REAL_GIT))
        junk = self.fake_git("git-junk", "not a git")
        self.assertEqual(land.pinned_git_from((str(self.d / "missing"), junk, old, REAL_GIT)),
                         os.path.realpath(REAL_GIT))

    @unittest.skipIf(os.name == "nt", "the fake git is a shell script")
    def test_no_git_new_enough_refuses_and_names_every_candidate(self):
        old = self.fake_git("git-old", "git version 2.39.5 (Apple Git-154)")
        older = self.fake_git("git-older", "git version 2.30.1")
        missing = str(self.d / "missing")
        with self.assertRaises(land.LandError) as e:
            land.pinned_git_from((old, missing, older))
        text = str(e.exception)
        self.assertIn("no git at least 2.42", text)
        self.assertIn(f"{old}: git version 2.39.5 (Apple Git-154) (older than 2.42)", text)
        self.assertIn(f"{older}: git version 2.30.1 (older than 2.42)", text)
        self.assertIn(f"{missing}: not an executable", text)
        # a version equal to the minimum is enough
        exact = self.fake_git("git-exact", "git version 2.42.0")
        self.assertEqual(land.pinned_git_from((old, exact)), os.path.realpath(exact))

    @unittest.skipIf(os.name == "nt", "the fake git is a shell script")
    def test_the_env_smoke_fails_on_a_git_older_than_the_minimum(self):
        lander = land.Lander(self.r.work, "T", log=lambda *_: None)
        executed, failed, lines = land.env_smoke(lander, steps=("git",))
        self.assertEqual((executed, failed), (1, 0), lines)
        self.assertTrue(lines[0].startswith("ok   git: git version"), lines)
        self.assertIn(f"minimum {land.version_text(land.GIT_MIN_VERSION)}", lines[0])
        lander.git_argv = [self.fake_git("git-old", "git version 2.39.5 (Apple Git-154)")]
        executed, failed, lines = land.env_smoke(lander, steps=("git",))
        self.assertEqual((executed, failed), (1, 1), lines)
        self.assertIn("git 2.39.5 is older than 2.42 (GIT_MIN_VERSION)", lines[0])


class Harness(Isolated):
    """The guards of this test module: no Lander on this checkout, no network, no real gh."""

    def tripped(self) -> str:
        text = TRIPWIRE.read_text(encoding="utf-8") if TRIPWIRE.exists() else ""
        if TRIPWIRE.exists():
            TRIPWIRE.unlink()
        return text

    def test_the_tests_own_checkout_is_refused_before_any_git_call(self):
        def no_git():
            raise AssertionError("a git command line was built")
        old = land.git_argv
        land.git_argv = no_git
        try:
            for root in (REAL_ROOT, REAL_ROOT / "scripts" / ".."):
                with self.assertRaisesRegex(land.LandError, "forbidden root"):
                    land.Lander(root, "T", log=lambda *_: None)
                with self.assertRaisesRegex(land.LandError, "forbidden root"):
                    FakeLander(root, "T")
        finally:
            land.git_argv = old
        self.assertIn(os.path.realpath(REAL_ROOT), land.FORBIDDEN_ROOTS)

    def test_the_sandbox_origin_is_local(self):
        assert_local_origin(self.r.work, self.r.dir)
        for url in ("https://github.com/o/r.git", "git@github.com:o/r.git", str(REAL_ROOT)):
            git(self.r.work, "remote", "set-url", "origin", url)
            with self.assertRaisesRegex(AssertionError, "refusing to run the test"):
                assert_local_origin(self.r.work, self.r.dir)
        git(self.r.work, "remote", "set-url", "origin", str(self.r.origin))
        git(self.r.work, "config", f"url.https://github.com/o/r.git.insteadOf", str(self.r.origin))
        with self.assertRaisesRegex(AssertionError, "refusing to run the test"):
            assert_local_origin(self.r.work, self.r.dir)

    def test_a_network_argument_trips(self):
        lander = land.Lander(self.r.work, "T", log=lambda *_: None)
        out = lander.git("ls-remote", "https://github.com.invalid/o/r", check=False)
        self.assertEqual(out, "")
        self.assertIn("git: network argument 'https://github.com.invalid/o/r'", self.tripped())

    def test_a_remote_that_reaches_the_network_trips(self):
        git(self.r.work, "remote", "add", "far", "ssh://git@unroutable.invalid/o/r.git")
        lander = land.Lander(self.r.work, "T", log=lambda *_: None)
        for args in (("fetch", "-q", "far"), ("push", "-q", "far", "HEAD:refs/heads/x"), ("ls-remote", "far")):
            lander.git(*args, check=False)
            self.assertIn("reaches 'ssh://git@unroutable.invalid/o/r.git'", self.tripped(), args)
        # the prefix is the origin URL exactly as the clone wrote it (a path with the separators
        # of the platform: a hand-built prefix did not match on Windows and the push stayed local)
        origin_url = git(self.r.work, "config", "--get", "remote.origin.url")
        git(self.r.work, "config", "url.ssh://git@unroutable.invalid/x.git.pushInsteadOf", origin_url)
        self.assertEqual(subprocess.run([REAL_GIT, "-C", str(self.r.work), "remote", "get-url", "--push", "origin"],
                                        capture_output=True, text=True).stdout.strip(),
                         "ssh://git@unroutable.invalid/x.git", "the pushInsteadOf really applies")
        lander.git("push", "-q", "origin", "HEAD:refs/heads/x", check=False)
        self.assertIn("push reaches 'ssh://git@unroutable.invalid/x.git'", self.tripped())

    def test_a_remote_that_cannot_be_resolved_trips(self):
        lander = land.Lander(self.r.work, "T", log=lambda *_: None)
        # a local path given as the repository: not a configured remote, so its push URL
        # cannot be resolved; the tripwire refuses instead of guessing that it is local
        lander.git("push", "-q", str(self.r.origin), "HEAD:refs/heads/x", check=False)
        self.assertIn("cannot resolve", self.tripped())
        self.assertEqual(git(self.r.upstream, "ls-remote", "origin", "refs/heads/x"), "", "nothing was pushed")
        # a name that is no remote and no path: resolves to itself, which is not local
        lander.git("fetch", "-q", "nosuchremote", check=False)
        self.assertIn("fetch reaches 'nosuchremote'", self.tripped())

    def test_main_options_that_redirect_git_trip(self):
        git(self.r.work, "remote", "add", "far", "ssh://git@unroutable.invalid/o/r.git")
        lander = land.Lander(self.r.work, "T", log=lambda *_: None)
        net = str(self.r.dir / "net")
        for opt in ("--git-dir", "--work-tree", "--namespace", "--super-prefix", "--exec-path", "--config-env",
                    "--shallow-file", "-C"):
            for form in ([opt, net], [f"{opt}={net}"]):
                if opt == "-C" and "=" in form[0]:
                    continue
                with self.subTest(form=form):
                    lander.git(*form, "push", "-q", "far", "HEAD:refs/heads/x", check=False)
                    self.assertIn(f"main option {opt} redirects git", self.tripped())
        lander.git("--bare", "push", "-q", "origin", "HEAD:refs/heads/x", check=False)
        self.assertIn("main option --bare redirects git", self.tripped())

    def test_an_undetermined_subcommand_trips(self):
        lander = land.Lander(self.r.work, "T", log=lambda *_: None)
        for args, why in ((("--frobnicate", "push", "-q", "origin"), "unknown main option '--frobnicate'"),
                          (("-x", "status"), "unknown main option '-x'"),
                          (("--version",), "unknown main option '--version'"),
                          (("-c",), "main option -c without its value"),
                          (("-c", "a.b=c"), "no subcommand"),
                          (("--attr-source",), "main option --attr-source without its value")):
            with self.subTest(args=args):
                lander.git(*args, check=False)
                self.assertIn(why, self.tripped())

    def test_land_py_argv_shapes_pass(self):
        lander = land.Lander(self.r.work, "T", log=lambda *_: None)
        tree = land.EMPTY_TREE
        self.assertTrue(lander.git(*lander.ident_cfg, f"--attr-source={tree}", "rev-parse", "HEAD"))
        self.assertTrue(lander.git("-c", "core.editor=true", "--no-pager", "rev-parse", "HEAD"))
        self.assertTrue(lander.git("--attr-source", tree, "rev-parse", "HEAD"))
        self.assertEqual(self.tripped(), "")

    def test_local_git_passes_through(self):
        lander = land.Lander(self.r.work, "T", log=lambda *_: None)
        lander.git("fetch", "-q", "origin")
        self.assertTrue(lander.git("ls-remote", "origin", "main"))
        self.assertEqual(lander.git("remote", "get-url", "--push", "origin"), str(self.r.origin))
        self.assertEqual(self.tripped(), "")

    def test_a_real_gh_trips(self):
        lander = land.Lander(self.r.work, "T", log=lambda *_: None)
        with self.assertRaisesRegex(land.LandError, "gh is not logged in"):
            lander.check_gh_auth()
        self.assertIn("gh: auth status --active --hostname github.com", self.tripped())

    def test_a_trip_fails_the_test(self):
        class Inner(Isolated):
            def test_x(self):
                land.Lander(self.r.work, "T", log=lambda *_: None).git("ls-remote", "git@github.com:o/r", check=False)
        result = unittest.TestResult()
        unittest.defaultTestLoader.loadTestsFromTestCase(Inner).run(result)
        self.assertEqual(len(result.failures), 1, result.failures)
        self.assertIn("tripwire fired", result.failures[0][1])
        self.assertFalse(TRIPWIRE.exists())

    def test_no_live_test_runs_in_ci(self):
        self.assertFalse(live_enabled({"CI": "true", "LAND_LIVE_TESTS": "1"}))
        self.assertFalse(live_enabled({}))
        self.assertTrue(live_enabled({"LAND_LIVE_TESTS": "1"}))
        self.assertEqual(LIVE_TESTS, ["GhEnvironment.test_a_real_gh_ignores_a_hostile_host"])
        if os.environ.get("CI"):
            self.assertFalse(live_enabled(os.environ), "a live test would run in CI")
            for name in LIVE_TESTS:
                cls, meth = name.split(".")
                fn = getattr(globals()[cls], meth)
                self.assertTrue(getattr(fn, "__unittest_skip__", False), name)


class ChildTools(Isolated):
    """The tools land.py's children need resolve on the child PATH: python3 is the interpreter
    running land.py (>= 3.11, for tomllib), then cargo / rustc / rust-analyzer, bash, git."""

    def test_the_running_python_comes_first(self):
        for cargo in (False, True):
            first = land.safe_path(cargo).split(os.pathsep)[0]
            self.assertEqual(first, land.python_dir(), cargo)
        if os.name != "nt":
            import shutil
            exe = shutil.which("python3", path=land.safe_path(cargo=True))
            self.assertEqual(os.path.dirname(exe), land.python_dir())
            self.assertEqual(os.path.realpath(exe), os.path.realpath(sys.executable))
        self.assertIn(land.cargo_bin(), land.safe_path(cargo=True).split(os.pathsep))
        self.assertNotIn(land.cargo_bin(), land.safe_path().split(os.pathsep))
        self.assertIn(os.path.dirname(land.pinned_git()), land.safe_path().split(os.pathsep))

    @unittest.skipIf(os.name == "nt", "python3 is a POSIX name; Windows children do not run the scripts")
    def test_python3_in_the_child_env_is_this_interpreter(self):
        lander = land.Lander(self.r.work, "T", log=lambda *_: None)
        r = subprocess.run(["python3", "-c", "import sys, tomllib; print(sys.executable)"], cwd=self.r.work,
                           env=lander.child_env(), capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)
        got = r.stdout.strip()
        self.assertTrue(os.path.dirname(got) == os.path.dirname(sys.executable)
                        or os.path.realpath(got) == os.path.realpath(sys.executable), (got, sys.executable))

    def _expected_rust(self, lander):
        """cargo / rustc found on the child PATH the way land.py resolves them (this step may run
        before the CI installs a toolchain, so their presence is the machine's, not a given)"""
        import shutil
        path = lander.child_env()["PATH"]
        return [t for t in ("cargo", "rustc") if shutil.which(t, path=path) is None]

    def test_the_env_smoke_executes_the_tools(self):
        lander = land.Lander(self.r.work, "T", log=lambda *_: None)
        executed, failed, lines = land.env_smoke(lander)
        text = "\n".join(lines)
        missing = self._expected_rust(lander)
        self.assertGreaterEqual(executed, 4 - len(missing), text)
        self.assertTrue(any(l.startswith("ok   python3: ") for l in lines), text)
        self.assertTrue(any(l.startswith("ok   python-env: ") for l in lines), text)
        self.assertTrue(any(l.startswith("ok   git: git version") for l in lines), text)
        for tool in ("cargo", "rustc"):
            if tool in missing:
                self.assertIn(f"FAIL {tool}: {land.missing_tool_reason(tool)}", lines, text)
            else:
                self.assertTrue(any(l.startswith(f"ok   {tool}: ") for l in lines), text)
        self.assertEqual(failed, len(missing), text)
        self.assertNotIn("No such file", text)
        self.assertIn(f"env-smoke: executed {executed}, skipped ", text)

    def test_ci_runs_the_landing_tests_after_the_toolchain_install(self):
        # every job of ci.yml that runs these tests installs the toolchain first: the child PATH
        # holds the cargo directory, which a runner image may fill only at the install
        import re
        ci = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".github", "workflows", "ci.yml")
        with open(ci, encoding="utf-8") as f:
            text = f.read()
        compared = 0
        for block in re.split(r"\n  [A-Za-z0-9_-]+:\n", text):
            names = re.findall(r"^\s+- name: (.+)$", block, re.M)
            if "Landing script (tests)" in names:
                self.assertIn("Install Rust toolchain", names, "a job runs the landing tests without a toolchain step")
                self.assertGreater(names.index("Landing script (tests)"), names.index("Install Rust toolchain"))
                compared += 1
        self.assertGreater(compared, 0, "no job of ci.yml runs the landing tests (compared nothing)")

    def test_a_missing_toolchain_is_named_not_an_os_error(self):
        # an empty cargo directory: whatever the system directories hold, a tool that is not
        # found is reported with the directories searched, and counted as a failure
        import tempfile
        with tempfile.TemporaryDirectory() as empty:
            old = os.environ.get("CARGO_HOME")
            os.environ["CARGO_HOME"] = empty
            try:
                lander = land.Lander(self.r.work, "T", log=lambda *_: None)
                missing = self._expected_rust(lander)
                executed, failed, lines = land.env_smoke(lander, steps=("cargo", "rustc"))
                reason = land.missing_tool_reason("cargo")
            finally:
                if old is None:
                    del os.environ["CARGO_HOME"]
                else:
                    os.environ["CARGO_HOME"] = old
        text = "\n".join(lines)
        self.assertIn(empty, reason)
        self.assertEqual(executed, 2 - len(missing), text)
        # with both missing nothing ran, which is itself a failure (compared nothing)
        self.assertEqual(failed, len(missing) + (executed == 0), text)
        if executed == 0:
            self.assertIn("env-smoke: nothing executed (compared nothing)", lines)
        for tool in missing:
            self.assertTrue(any(l.startswith(f"FAIL {tool}: not found on the child PATH (the cargo "
                                             f"directory {empty}") for l in lines), text)
        self.assertNotIn("No such file", text)

    @unittest.skipIf(os.name == "nt", "the stand-in tools are POSIX scripts")
    def test_a_named_cargo_directory_is_where_the_cargo_children_look(self):
        # a toolchain manager can keep its cargo outside $CARGO_HOME/bin (the CI image does);
        # the caller names that directory and the cargo children use it, $CARGO_HOME/bin not
        import tempfile
        from unittest import mock
        with tempfile.TemporaryDirectory() as named, tempfile.TemporaryDirectory() as empty:
            for tool in ("cargo", "rustc"):
                exe = os.path.join(named, tool)
                with open(exe, "w", encoding="utf-8") as f:
                    f.write(f"#!/bin/sh\necho '{tool} 0.0.0 (stand-in)'\n")
                os.chmod(exe, 0o755)
            with mock.patch.dict(os.environ, {"LAND_CARGO_DIR": named, "CARGO_HOME": empty}):
                self.assertEqual(land.cargo_bin(), named)
                self.assertIn(named, land.safe_path(cargo=True).split(os.pathsep))
                self.assertNotIn(os.path.join(empty, "bin"), land.safe_path(cargo=True).split(os.pathsep))
                lander = land.Lander(self.r.work, "T", log=lambda *_: None)
                executed, failed, lines = land.env_smoke(lander, steps=("cargo", "rustc"))
        self.assertEqual((executed, failed), (2, 0), lines)
        self.assertTrue(any(l.startswith("ok   cargo: ") and "stand-in" in l for l in lines), lines)

    def test_a_named_directory_without_cargo_is_named_in_the_failure(self):
        import tempfile
        from unittest import mock
        with tempfile.TemporaryDirectory() as empty:
            with mock.patch.dict(os.environ, {"LAND_CARGO_DIR": empty}):
                reason = land.missing_tool_reason("cargo")
                lander = land.Lander(self.r.work, "T", log=lambda *_: None)
                missing = self._expected_rust(lander)
                executed, failed, lines = land.env_smoke(lander, steps=("cargo",))
        self.assertIn(empty, reason)
        self.assertIn("LAND_CARGO_DIR", reason)
        if missing:   # no cargo in the system directories either
            self.assertIn(f"FAIL cargo: {reason}", lines)

    def test_the_env_smoke_step_names_the_cargo_it_resolved(self):
        # the step starts land.py from an emptied environment: the cargo of the step's own PATH
        # has to be passed by name, or a cargo outside $CARGO_HOME/bin is not found (ci.yml and
        # the local preflight both)
        import re
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        compared = 0
        for rel in (os.path.join(".github", "workflows", "ci.yml"), os.path.join("scripts", "preflight.sh")):
            with open(os.path.join(root, rel), encoding="utf-8") as f:
                text = f.read()
            calls = [l for l in text.splitlines() if "land.py --env-smoke" in l and "env -i" in l]
            self.assertTrue(calls, f"{rel}: no env -i land.py --env-smoke line")
            for line in calls:
                self.assertRegex(line, r'LAND_CARGO_DIR="\$\{?cargo_dir\}?"', f"{rel}: {line.strip()}")
                compared += 1
            self.assertIn('command -v cargo', text, rel)
            self.assertRegex(text, r"cargo is not on the PATH", rel)
        self.assertGreaterEqual(compared, 3, "fewer env-smoke calls than ci.yml (2) + preflight (1)")

    def test_nothing_executed_fails(self):
        lander = land.Lander(self.r.work, "T", log=lambda *_: None)
        executed, failed, lines = land.env_smoke(lander, steps=())
        self.assertEqual(executed, 0)
        self.assertGreater(failed, 0)
        self.assertIn("env-smoke: nothing executed (compared nothing)", lines)
        # independent of the runner's tools: git is always there (pinned)
        executed, failed, lines = land.env_smoke(lander, steps=("git",))
        self.assertEqual((executed, failed), (1, 0), lines)
        with self.assertRaisesRegex(land.LandError, "unknown step"):
            land.env_smoke(lander, steps=("make",))

    def test_a_failing_step_fails(self):
        lander = land.Lander(self.r.work, "T", log=lambda *_: None)
        old = land.python_dir
        d = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, d, True)
        if os.name != "nt":
            (d / "python3").write_text("#!/bin/sh\nexit 3\n")
            (d / "python3").chmod(0o755)
        land.python_dir = lambda: str(d)
        try:
            executed, failed, lines = land.env_smoke(lander, steps=("python3",))
        finally:
            land.python_dir = old
        if os.name != "nt":
            self.assertEqual((executed, failed), (1, 1), lines)
            self.assertTrue(lines[0].startswith("FAIL python3: exit 3"), lines)

    @unittest.skipIf(os.name == "nt", "a shell script as python3")
    def test_another_python3_fails(self):
        lander = land.Lander(self.r.work, "T", log=lambda *_: None)
        d = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, d, True)
        (d / "python3").write_text("#!/bin/sh\necho 3.9.6\necho /usr/bin/python3\n")
        (d / "python3").chmod(0o755)
        old = land.python_dir
        land.python_dir = lambda: str(d)
        try:
            executed, failed, lines = land.env_smoke(lander, steps=("python3",))
        finally:
            land.python_dir = old
        self.assertEqual((executed, failed), (1, 1), lines)
        self.assertIn("is '/usr/bin/python3', not the interpreter running land.py", lines[0])

    def fake_cargo(self, rustup_which: str | None, analyzer_exit: int = 0) -> Path:
        """a cargo bin directory with a rustup and a rust-analyzer proxy: `rustup which
        rust-analyzer` prints `rustup_which` (exit 0) or fails like a missing component (None)"""
        d = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, d, True)
        real = d / "real-rust-analyzer"
        real.write_text(f"#!/bin/sh\necho rust-analyzer 0.0.0-fake\nexit {analyzer_exit}\n")
        which = (f"echo {real}" if rustup_which == "real" else
                 "echo \"error: Unknown binary 'rust-analyzer' in official toolchain 'stable'\" >&2; exit 1")
        (d / "rustup").write_text(f"#!/bin/sh\nif [ \"$1\" = which ]; then {which}; fi\n")
        (d / "rust-analyzer").write_text("#!/bin/sh\necho \"error: Unknown binary 'rust-analyzer'\" >&2\nexit 1\n")
        for f in (real, d / "rustup", d / "rust-analyzer"):
            f.chmod(0o755)
        old = land.cargo_bin
        land.cargo_bin = lambda: str(d)
        self.addCleanup(setattr, land, "cargo_bin", old)
        return d

    @unittest.skipIf(os.name == "nt", "shell-script fakes of rustup")
    def test_rust_analyzer_proxy_without_the_component_is_skipped(self):
        self.fake_cargo(None)
        lander = land.Lander(self.r.work, "T", log=lambda *_: None)
        executed, failed, lines = land.env_smoke(lander, steps=("rust-analyzer", "git"))
        self.assertEqual((executed, failed), (1, 0), lines)
        self.assertIn("skip rust-analyzer: rustup: the component is not installed in the active toolchain", lines)
        self.assertIn("env-smoke: executed 1, skipped 1", lines)

    @unittest.skipIf(os.name == "nt", "shell-script fakes of rustup")
    def test_an_installed_rust_analyzer_that_fails_fails(self):
        self.fake_cargo("real", analyzer_exit=2)
        lander = land.Lander(self.r.work, "T", log=lambda *_: None)
        executed, failed, lines = land.env_smoke(lander, steps=("rust-analyzer",))
        self.assertEqual((executed, failed), (1, 1), lines)
        self.assertTrue(lines[0].startswith("FAIL rust-analyzer: exit 2"), lines)
        self.fake_cargo("real", analyzer_exit=0)
        executed, failed, lines = land.env_smoke(lander, steps=("rust-analyzer",))
        self.assertEqual((executed, failed), (1, 0), lines)
        self.assertIn("real-rust-analyzer", lines[0])

    def test_the_git_line_names_the_pinned_git(self):
        lander = land.Lander(self.r.work, "T", log=lambda *_: None)
        _, _, lines = land.env_smoke(lander, steps=("git",))
        self.assertTrue(lines[0].startswith("ok   git: git version"), lines)
        self.assertIn(f"({land.pinned_git()} via the tests' tripwire, minimum "
                      f"{land.version_text(land.GIT_MIN_VERSION)})", lines[0])

    def test_the_cli_exit_code(self):
        import contextlib
        import io
        old = land.SMOKE_STEPS
        out = io.StringIO()
        try:
            land.SMOKE_STEPS = ()
            with contextlib.redirect_stdout(out), contextlib.chdir(self.r.work):
                rc = land.main(["--env-smoke"])
        finally:
            land.SMOKE_STEPS = old
        self.assertEqual(rc, 1, out.getvalue())
        self.assertIn("env-smoke: executed 0, skipped 0", out.getvalue())


class ChildPython(Isolated):
    """A child python started by land.py runs the interpreter's own code only, whatever the
    ambient environment plants (PYTHONPATH, PYTHONHOME, PYTHONSTARTUP, user site-packages)."""

    def hostile(self, drop=()):
        d = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, d, True)
        env, marker, probe = land.hostile_python_env(str(d))
        land.plant_user_site(env, marker)
        for k in drop:
            env.pop(k)
        saved = {k: os.environ.get(k) for k in env}

        def restore():
            for k, v in saved.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v
        self.addCleanup(restore)
        os.environ.update(env)        # ambient, not a minimal environment
        return env, Path(marker), probe

    def child_env(self):
        return land.Lander(self.r.work, "T", log=lambda *_: None).child_env()

    def test_no_python_variable_reaches_a_child(self):
        self.hostile()
        env = self.child_env()
        self.assertEqual(sorted(k for k in env if k.startswith("PYTHON")),
                         sorted(land.CHILD_PYTHON_ENV))
        for k, v in land.CHILD_PYTHON_ENV.items():
            self.assertEqual(env[k], v)
        for k in ("PYTHONPATH", "PYTHONHOME", "PYTHONSTARTUP", "PYTHONUSERBASE", "PYTHONINSPECT", "PYTHONSAFEPATH",
                  "PYTHONWARNINGS", "VIRTUAL_ENV", "__PYVENV_LAUNCHER__"):
            self.assertNotIn(k, env)
        self.assertIn("HOME", env)   # kept (credentials, gh): its user site is disabled instead

    def test_the_probe_runs_clean(self):
        env, marker, probe = self.hostile()
        r = subprocess.run([sys.executable, probe], env=self.child_env(), capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)
        got = json.loads(r.stdout.strip().splitlines()[-1])
        self.assertEqual(got["sibling"], "probe")
        self.assertFalse(got["user_site"])
        self.assertFalse(marker.exists(), marker.read_text() if marker.exists() else "")

    def test_a_real_script_with_a_sibling_import_runs_clean(self):
        # scripts/test_ansi.py imports its sibling ansi.py and re / unittest from the stdlib;
        # the planted directory has all three names
        env, marker, _ = self.hostile()
        r = subprocess.run([sys.executable, str(REAL_ROOT / "scripts" / "test_ansi.py")], cwd=self.r.work,
                           env=self.child_env(), capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr[-500:])
        self.assertIn("OK", r.stderr)
        self.assertFalse(marker.exists(), marker.read_text() if marker.exists() else "")

    def test_without_the_scrub_the_plant_would_run(self):
        # the control: the same hostile variables, not scrubbed (PYTHONHOME dropped, so the
        # interpreter starts): the planted json / user-site code runs
        env, marker, probe = self.hostile(drop=("PYTHONHOME",))
        raw = {**os.environ}
        r = subprocess.run([sys.executable, probe], env=raw, capture_output=True, text=True)
        self.assertTrue(marker.exists(), r.stdout + r.stderr)

    def test_the_env_smoke_step_catches_a_broken_sanitizer(self):
        # the smoke injects the hostile environment itself: with the scrub or the user-site
        # setting broken, its python-env step fails (a minimal environment around it, as in CI,
        # changes nothing)
        lander = land.Lander(self.r.work, "T", log=lambda *_: None)
        for attr, broken in (("SCRUBBED_ENV_RE", re.compile(r"^(?!PYTHON)(" + land.SCRUBBED_ENV_RE.pattern[1:] + ")")),
                             ("CHILD_PYTHON_ENV", {})):
            old = getattr(land, attr)
            setattr(land, attr, broken)
            try:
                executed, failed, lines = land.env_smoke(lander, steps=("python-env",))
            finally:
                setattr(land, attr, old)
            self.assertEqual((executed, failed), (1, 1), (attr, lines))
            self.assertTrue(lines[0].startswith("FAIL python-env: "), lines)

    def test_the_env_smoke_step(self):
        lander = land.Lander(self.r.work, "T", log=lambda *_: None)
        executed, failed, lines = land.env_smoke(lander, steps=("python-env",))
        self.assertEqual((executed, failed), (1, 0), lines)
        self.assertTrue(lines[0].startswith("ok   python-env: sibling=probe user_site=False"), lines)


class AmbientEnv(Isolated):
    """The key cases in a child process whose environment is hostile throughout."""

    KEY = ["Landing.test_a_denied_committer_in_the_range_is_refused",
           "Landing.test_the_landed_identity_is_read_back_from_the_remote",
           "Landing.test_an_ambient_git_env_does_not_force_a_rebase",
           "Landing.test_landed_commits_carry_the_fixed_committer",
           "Landing.test_a_src_only_change_takes_the_ci_lane",
           "Landing.test_code_upstream_in_other_files_reruns_preflight_on_the_rebased_tree",
           "Landing.test_wrong_author_is_refused",
           "Identity.test_the_override_is_refused",
           "WaitEvidence.test_all_green_passes",
           "WaitAfter.test_all_green",
           "LawState.test_an_unmoved_state_lands_and_the_script_saw_the_candidate_at_the_landed_sha",
           "LawState.test_exit_1_refuses_even_with_a_moving_verdict"]

    def test_the_key_cases_pass_under_a_hostile_environment(self):
        elsewhere = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, elsewhere, True)
        subprocess.run(["git", "init", "-q", str(elsewhere)], check=True)
        env = {**os.environ, **hostile_env(elsewhere)}
        r = subprocess.run([sys.executable, os.path.abspath(__file__), *self.KEY], env=env,
                           capture_output=True, text=True, timeout=600)
        self.assertEqual(r.returncode, 0, r.stderr[-3000:])
        self.assertIn(f"Ran {len(self.KEY)} tests", r.stderr)


class Verdict(Isolated):
    """run_verdict, one state per case."""
    W = {"file": "w.yml", "name": "W", "cls": "landing", "legs": [], "jobs": {}}
    L = {"file": "ci.yml", "name": "CI", "cls": "landing", "legs": ["Test (m)"], "jobs": {}}
    A = {"file": "u.yml", "name": "U", "cls": "after-landing", "legs": [],
         "jobs": {"changes": "Changed paths", "gate": "Gate", "h": "H"}}

    def v(self, w, status="completed", concl="success", jobs=None):
        return land.run_verdict(w, {"databaseId": 1, "status": status, "conclusion": concl}, jobs)[0]

    def test_plain(self):
        self.assertEqual(land.run_verdict(self.W, None, None)[0], "missing")
        self.assertEqual(self.v(self.W), "ok")
        self.assertEqual(self.v(self.W, concl="failure"), "red")
        self.assertEqual(self.v(self.W, concl="cancelled"), "dropped")
        self.assertEqual(self.v(self.W, concl="skipped"), "dropped")
        self.assertEqual(self.v(self.W, status="queued", concl=""), "waiting")

    def test_legs(self):
        j = lambda n, s, c="": {"name": n, "status": s, "conclusion": c}  # noqa: E731
        self.assertEqual(self.v(self.L, status="in_progress", concl=""), "need-jobs")
        self.assertEqual(self.v(self.L, status="in_progress", concl="", jobs=[]), "waiting")
        ok = [j("a", "completed", "success"), j("Test (m)", "in_progress")]
        self.assertEqual(self.v(self.L, status="in_progress", concl="", jobs=ok), "ok")
        self.assertEqual(self.v(self.L, status="in_progress", concl="", jobs=[ok[0], j("Test (m)", "queued")]), "waiting")
        self.assertEqual(self.v(self.L, status="in_progress", concl="", jobs=[j("a", "in_progress"), ok[1]]), "waiting")
        self.assertEqual(self.v(self.L, status="in_progress", concl="", jobs=[j("a", "completed", "failure"), ok[1]]), "red")
        self.assertEqual(self.v(self.L, status="in_progress", concl="", jobs=[j("a", "completed", "skipped"), ok[1]]), "red")
        self.assertEqual(self.v(self.L, status="in_progress", concl="", jobs=[ok[0]]), "waiting")
        self.assertEqual(self.v(self.L, concl="failure", jobs=[ok[0]]), "red")
        self.assertEqual(self.v(self.L), "ok")

    def test_after_landing(self):
        j = lambda n, s, c="": {"name": n, "status": s, "conclusion": c}  # noqa: E731
        ch = j("Changed paths", "completed", "success")
        run = dict(status="in_progress", concl="")
        self.assertEqual(self.v(self.A, **run, jobs=[ch, j("H", "in_progress"), j("Gate", "pending")]), "ok")
        self.assertEqual(self.v(self.A, **run, jobs=[ch, j("H", "completed", "skipped")]), "ok")
        self.assertEqual(self.v(self.A, **run, jobs=[ch, j("H", "queued")]), "waiting")
        self.assertEqual(self.v(self.A, **run, jobs=[ch, j("H", "completed", "failure")]), "red")
        self.assertEqual(self.v(self.A, **run, jobs=[ch, j("H", "completed", "skipped"), j("H2", "in_progress")]), "red")
        self.assertEqual(self.v(self.A, **run, jobs=[j("Changed paths", "in_progress")]), "waiting")
        self.assertEqual(self.v(self.A, **run, jobs=[j("Changed paths", "completed", "failure")]), "red")
        self.assertEqual(self.v(self.A, **run, jobs=[ch]), "waiting")
        self.assertEqual(self.v(self.A, **run, jobs=[j("H", "in_progress")]), "waiting")
        self.assertEqual(self.v(self.A, concl="cancelled"), "dropped")


class LawState(Isolated):
    """check_law_state: before the push to main, ALICE-Law's land_law_state.py is asked whether
    landing the commit moves Law's conformance state; exit 0 lands with either verdict (the
    report-only Law), any other exit / a missing or doubled verdict / a Law that cannot be read /
    a time limit refuse with nothing pushed."""

    def landing(self) -> str:
        commit(self.r.work, {"src/b.rs": "fn b() {}\n", "CHANGELOG.md": "# Changelog\n\n## [Unreleased]\n\n- start\n- b\n"},
               "feat: b")
        return self.r.origin_head()

    def test_an_unmoved_state_lands_and_the_script_saw_the_candidate_at_the_landed_sha(self):
        record = Path(tempfile.mkdtemp(prefix="law-record-")) / "calls.jsonl"
        self.addCleanup(shutil.rmtree, record.parent, True)
        self.landing()
        lander = self.r.lander()
        lander.law_url = fake_law(0, record)
        sha = lander.land()
        self.assertEqual(self.r.origin_head(), sha)
        self.assertTrue(any(l.startswith("Law state: unmoved (compared with ALICE-Law main ") for l in lander.record),
                        lander.record)
        calls = [json.loads(l) for l in record.read_text(encoding="utf-8").splitlines()]
        self.assertEqual(len(calls), 1)
        argv = calls[0]["argv"]
        self.assertEqual(argv[0], "--candidate")
        name, _, rest = argv[1].partition("=")
        where, _, rev = rest.rpartition("@")
        self.assertEqual((name, rev), ("ALICE-Physics", sha))
        self.assertTrue(os.path.isabs(where), where)

    def redirected(self, key: str) -> tuple[str, str, Path]:
        """a Law URL that a global `url.<other>.<key>` rewrites: (the Law URL, the other one,
        the HOME holding that config)"""
        law = fake_law(0)
        other = fake_law(0)
        home = Path(tempfile.mkdtemp(prefix="law-home-"))
        self.addCleanup(shutil.rmtree, home, True)
        (home / ".config" / "git").mkdir(parents=True)
        for f in (home / ".gitconfig", home / ".config" / "git" / "config"):
            f.write_text("", encoding="utf-8")
            subprocess.run([land.pinned_git(), "config", "--file", str(f), "--add", f"url.{other}.{key}", law], check=True)
        return law, other, home

    def refused_through(self, key: str, label: str) -> None:
        before = self.landing()
        law, other, home = self.redirected(key)
        old = {k: os.environ.get(k) for k in ("HOME", "XDG_CONFIG_HOME")}
        os.environ.update({"HOME": str(home), "XDG_CONFIG_HOME": str(home / ".config")})
        try:
            lander = self.r.lander()
            lander.law_url = law
            with self.assertRaises(land.LandError) as cm:
                lander.land()
        finally:
            for k, v in old.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v
        msg = str(cm.exception)
        self.assertIn(f"ALICE-Law's {label} resolves to {other!r}", msg)
        self.assertIn("nothing was pushed", msg)
        self.assertEqual(self.r.origin_head(), before)

    def test_an_insteadof_that_redirects_the_law_fetch_refuses(self):
        self.refused_through("insteadOf", "fetch URL")

    def test_a_pushinsteadof_that_redirects_the_law_push_url_refuses(self):
        self.refused_through("pushInsteadOf", "push URL")

    def test_the_script_gets_the_pinned_git_and_the_forced_config(self):
        record = Path(tempfile.mkdtemp(prefix="law-record-")) / "calls.jsonl"
        self.addCleanup(shutil.rmtree, record.parent, True)
        self.landing()
        lander = self.r.lander()
        lander.law_url = fake_law(0, record)
        lander.land()
        call = json.loads(record.read_text(encoding="utf-8").splitlines()[0])
        self.assertEqual(call["git"], os.path.realpath(land.pinned_git()))
        forced = [land.FORCED_GIT_CONFIG[i + 1].partition("=") for i in range(0, len(land.FORCED_GIT_CONFIG), 2)]
        self.assertEqual(call["config"], [[k, v] for k, _, v in forced])
        self.assertTrue(os.path.basename(call["cwd"]) == "law", call["cwd"])

    def test_exit_1_refuses_even_with_a_moving_verdict(self):
        # exit 0 is the only exit that reports a state: there is no state to record any more, so
        # an exit 1 asks for nothing and names no command
        before = self.landing()
        lander = self.r.lander()
        lander.law_url = fake_law(1)
        law_sha = git(Path(lander.law_url), "rev-parse", "HEAD")
        with self.assertRaises(land.LandError) as cm:
            lander.land()
        text = str(cm.exception)
        self.assertIn(f"could not be computed (land_law_state exit 1, Law main {law_sha[:12]})", text)
        self.assertIn("ALICE-Physics: pass 9 -> 10, unverified 3 -> 2", text)
        self.assertNotIn("--write", text)
        self.assertNotIn("moves ALICE-Law's conformance state", text)
        self.assertIn("nothing was pushed to main", text)
        self.assertEqual(self.r.origin_head(), before)

    def test_an_exit_code_without_the_verdict_line_refuses(self):
        # exit 1 from a traceback is not a computed move, exit 0 that printed nothing is not
        # "unmoved": both are "could not be computed", nothing lands
        for rc, needle in ((11, "exit 1,"), (10, "exit 0 without")):
            with self.subTest(fake=rc):
                before = self.landing() if rc == 11 else self.r.origin_head()
                lander = self.r.lander()
                lander.law_url = fake_law(rc)
                with self.assertRaises(land.LandError) as cm:
                    lander.land()
                text = str(cm.exception)
                self.assertIn(f"could not be computed (land_law_state {needle}", text)
                self.assertNotIn("moves ALICE-Law's conformance state", text)
                self.assertIn("nothing was pushed to main", text)
                self.assertEqual(self.r.origin_head(), before)

    def test_the_verdict_after_more_than_3000_bytes_of_notes_is_read(self):
        # the verdict is the script's last line; a check that cut the output to a fixed length
        # before looking for it refused an unmoved state as "could not be computed"
        self.landing()
        lander = self.r.lander()
        lander.law_url = fake_law(20)
        sha = lander.land()
        self.assertEqual(self.r.origin_head(), sha)
        self.assertTrue(any(l.startswith("Law state: unmoved (compared with ALICE-Law main ") for l in lander.record),
                        lander.record)

    def test_the_moving_verdict_after_more_than_3000_bytes_of_notes_is_read(self):
        self.landing()
        lander = self.r.lander()
        lander.law_url = fake_law(21)
        sha = lander.land()
        self.assertEqual(self.r.origin_head(), sha)
        self.assertTrue(any(l.startswith("Law state: moves, reported (compared with ALICE-Law main ")
                            and l.endswith("ALICE-Physics: pass 9 -> 10, unverified 3 -> 2") for l in lander.record),
                        lander.record)

    def test_the_verdict_before_more_than_3000_bytes_of_stderr_is_read(self):
        # the verdict read from the whole output, not from the end that a message quotes
        self.landing()
        lander = self.r.lander()
        lander.law_url = fake_law(30)
        logged: list[str] = []
        lander.log = logged.append
        sha = lander.land()
        self.assertEqual(self.r.origin_head(), sha)
        # the summary line (the counts) is read from the whole output too
        self.assertTrue(any("224 gates compared" in l for l in logged), logged)
        self.assertTrue(any(l.startswith("Law state: unmoved (compared with ALICE-Law main ") for l in lander.record),
                        lander.record)

    def test_the_moving_verdict_before_more_than_3000_bytes_of_stderr_is_read(self):
        self.landing()
        lander = self.r.lander()
        lander.law_url = fake_law(31)
        sha = lander.land()
        self.assertEqual(self.r.origin_head(), sha)
        self.assertTrue(any(l.startswith("Law state: moves, reported (compared with ALICE-Law main ")
                            and l.endswith("ALICE-Physics: pass 9 -> 10, unverified 3 -> 2") for l in lander.record),
                        lander.record)

    def test_every_rebase_round_asks_again_with_the_sha_it_lands(self):
        # main moves after the first check: the second round's commit is a new SHA, and the
        # check runs again on it (a check made once, on the first SHA, would not see it)
        record = Path(tempfile.mkdtemp(prefix="law-record-")) / "calls.jsonl"
        self.addCleanup(shutil.rmtree, record.parent, True)
        self.landing()
        lander = self.r.lander()
        lander.law_url = fake_law(0, record)
        real = lander.check_law_state
        state = {"n": 0}

        def check_then_main_moves(sha: str) -> None:
            real(sha)
            state["n"] += 1
            if state["n"] == 1:  # main gains a commit between the check and the push
                self.r.push_upstream({"docs/other.md": "x\n"}, "docs: other")

        lander.check_law_state = check_then_main_moves
        sha = lander.land()
        calls = [json.loads(l) for l in record.read_text(encoding="utf-8").splitlines()]
        shas = [c["argv"][1].rpartition("@")[2] for c in calls]
        self.assertGreaterEqual(len(shas), 2, shas)
        self.assertEqual(shas[-1], sha)
        self.assertNotEqual(shas[0], sha)

    def test_a_reported_move_lands_and_records_the_counts(self):
        # the report-only Law: exit 0 with `state moves: yes`; the landing goes ahead and the
        # moved counts go into the landing record (a check that wanted `moves: no` for exit 0
        # refused every state-moving landing for good)
        self.landing()
        lander = self.r.lander()
        lander.law_url = fake_law(40)
        law_sha = git(Path(lander.law_url), "rev-parse", "HEAD")
        logged: list[str] = []
        lander.log = logged.append
        sha = lander.land()
        self.assertEqual(self.r.origin_head(), sha)
        self.assertIn(f"Law state: moves, reported (compared with ALICE-Law main {law_sha}): "
                      "ALICE-Physics: pass 9 -> 10, unverified 3 -> 2", lander.record)
        self.assertFalse(any(l.startswith("Law state: unmoved") for l in lander.record), lander.record)
        self.assertTrue(any("moves it (reported" in l and "224 gates compared" in l for l in logged), logged)

    def test_a_doubled_or_mismatched_verdict_refuses(self):
        # exit 0 printing both verdicts, exit 1 printing `moves: no`: neither is a computed state
        for rc, needle in ((41, "exit 0 both verdicts"), (42, "exit 1,")):
            with self.subTest(fake=rc):
                before = self.landing() if rc == 41 else self.r.origin_head()
                lander = self.r.lander()
                lander.law_url = fake_law(rc)
                with self.assertRaises(land.LandError) as cm:
                    lander.land()
                text = str(cm.exception)
                self.assertIn("could not be computed", text)
                self.assertIn(needle, text)
                self.assertNotIn("--write", text)
                self.assertIn("nothing was pushed to main", text)
                self.assertEqual(self.r.origin_head(), before)

    def test_a_script_past_its_time_limit_refuses(self):
        before = self.landing()
        lander = self.r.lander()
        lander.law_url = fake_law(50)
        lander.law_state_timeout = 2.0
        with self.assertRaises(land.LandError) as cm:
            lander.land()
        text = str(cm.exception)
        self.assertIn("land_law_state gave no answer in 2 s", text)
        self.assertIn("nothing was pushed to main", text)
        self.assertEqual(self.r.origin_head(), before)

    def test_a_script_past_its_time_limit_leaves_no_child_running(self):
        # the time limit stops the script's whole process tree: a child it started (a git or gh
        # read) stops with it, its heartbeat file then stays unchanged
        before = self.landing()
        lander = self.r.lander()
        lander.law_url = fake_law(51)
        law = Path(lander.law_url)
        beat = Path(tempfile.mkdtemp(prefix="law-beat-")) / "beat"
        self.addCleanup(shutil.rmtree, beat.parent, True)
        commit(law, {"scripts/beat": f"{beat}\n"}, "beat path")
        lander.law_state_timeout = 3.0
        start = time.monotonic()
        with self.assertRaises(land.LandError) as cm:
            lander.land()
        # the refusal comes at the limit, not when the child ends by itself (60 s): a kill of the
        # script alone leaves the child holding the output pipes, and the read waits for it
        took = time.monotonic() - start
        self.assertIn("land_law_state gave no answer in 3 s", str(cm.exception))
        self.assertLess(took, 30.0, f"the refusal took {took:.1f} s (the child kept the landing waiting)")
        self.assertEqual(self.r.origin_head(), before)
        self.assertTrue(beat.exists(), "the child never started (the test would prove nothing)")
        time.sleep(0.5)
        first = beat.read_text(encoding="utf-8")
        time.sleep(1.5)
        self.assertEqual(beat.read_text(encoding="utf-8"), first, "the script's child is still running")

    @unittest.skipIf(os.name == "nt", "a detached child does not hold a pipe the way a POSIX one does")
    def test_a_child_that_left_the_group_cannot_hold_the_refusal(self):
        # the read after the stop has a limit of its own: an escaped child holding the pipes (45 s here) cannot
        # keep the landing waiting
        before = self.landing()
        lander = self.r.lander()
        lander.law_url = fake_law(52)
        lander.law_state_timeout = 3.0
        start = time.monotonic()
        with self.assertRaises(land.LandError) as cm:
            lander.land()
        took = time.monotonic() - start
        self.assertIn("land_law_state gave no answer in 3 s", str(cm.exception))
        self.assertEqual(self.r.origin_head(), before)
        self.assertLess(took, 30.0, f"the refusal took {took:.1f} s (an escaped child kept the read open)")

    def test_a_law_fetch_past_its_time_limit_refuses(self):
        before = self.landing()
        lander = self.r.lander()
        lander.law_url = fake_law(0)
        lander.law_git_timeout = 1e-6
        with self.assertRaises(land.LandError) as cm:
            lander.land()
        text = str(cm.exception)
        self.assertIn("ALICE-Law's main could not be read from", text)
        self.assertIn("no answer in 1e-06 s", text)
        self.assertEqual(self.r.origin_head(), before)

    def test_a_state_that_cannot_be_computed_refuses(self):
        before = self.landing()
        lander = self.r.lander()
        lander.law_url = fake_law(2)
        with self.assertRaises(land.LandError) as cm:
            lander.land()
        self.assertIn("could not be computed (land_law_state exit 2", str(cm.exception))
        self.assertIn("1 finding(s)", str(cm.exception))
        self.assertEqual(self.r.origin_head(), before)

    def test_a_law_that_cannot_be_cloned_refuses(self):
        before = self.landing()
        lander = self.r.lander()
        lander.law_url = str(self.r.dir / "no-such-law")
        with self.assertRaises(land.LandError) as cm:
            lander.land()
        self.assertIn("ALICE-Law's main could not be read from", str(cm.exception))
        self.assertEqual(self.r.origin_head(), before)

    def test_a_law_without_the_script_refuses(self):
        before = self.landing()
        lander = self.r.lander()
        lander.law_url = fake_law(0, script=False)
        with self.assertRaises(land.LandError) as cm:
            lander.land()
        self.assertIn("has no scripts/land_law_state.py", str(cm.exception))
        self.assertEqual(self.r.origin_head(), before)

    def test_a_dry_run_asks_too(self):
        before = self.landing()
        lander = self.r.lander(dry_run=True)
        lander.law_url = fake_law(2)
        with self.assertRaises(land.LandError) as cm:
            lander.land()
        self.assertIn("could not be computed (land_law_state exit 2", str(cm.exception))
        self.assertEqual(self.r.origin_head(), before)

    def test_the_script_environment_starts_from_the_clean_one(self):
        # what clean_env() drops stays dropped, and the injected config is replaced, not added to
        old = {k: os.environ.get(k) for k in ("GIT_DIR", "GIT_TRACE", "GIT_CONFIG_COUNT", "GIT_CONFIG_KEY_0")}
        os.environ.update({"GIT_DIR": "/elsewhere", "GIT_TRACE": "1", "GIT_CONFIG_COUNT": "1",
                           "GIT_CONFIG_KEY_0": "core.hooksPath"})

        def restore():
            for k, v in old.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v
        self.addCleanup(restore)
        env = land.law_state_env(None)
        self.assertNotIn("GIT_DIR", env)
        self.assertNotIn("GIT_TRACE", env)
        self.assertEqual(env["GIT_CONFIG_COUNT"], str(len(land.FORCED_GIT_CONFIG) // 2))
        self.assertEqual(env["GIT_CONFIG_KEY_0"], "core.hooksPath")
        self.assertEqual(env["GIT_CONFIG_VALUE_0"], "/dev/null")
        first = env["PATH"].split(os.pathsep)
        self.assertEqual(first[:2], [land.python_dir(), os.path.dirname(land.pinned_git())])

    def test_the_default_law_url_is_github(self):
        self.assertEqual(land.Lander(self.r.work, "T", log=lambda *_: None).law_url,
                         "https://github.com/ext-sakamoro/ALICE-Law")





class PollDefaults(Isolated):
    def test_a_lander_polls_every_180_seconds_within_the_old_ceilings(self):
        lnd = land.Lander(self.r.work, "T-1", log=lambda *_: None)
        self.assertEqual(lnd.poll_seconds, 180)
        self.assertEqual(lnd.max_polls * lnd.poll_seconds, 2 * 3600)
        self.assertEqual(lnd.after_max_polls * lnd.poll_seconds, 3 * 3600)

class ApiQuota(unittest.TestCase):
    """the poll interval and the quota floor (GitHub's 5000 calls an hour are shared by the account)"""

    def lander(self, data, poll=land.MIN_POLL_SECONDS):
        class L(land.Lander):
            def __init__(self):  # (no repository: only the quota and the interval)
                self.poll_seconds = poll
                self.record = []
                self.logged = []
                self.log = self.logged.append

            def gh_json(self, *args):
                assert args == ("api", "rate_limit"), args
                return data
        return L()

    def quota(self, left, limit=5000):
        return {"resources": {"core": {"remaining": left, "limit": limit, "reset": 1700000000}}}

    def setUp(self):
        land.FAST_POLL_FOR_TESTS = False
        self.addCleanup(setattr, land, "FAST_POLL_FOR_TESTS", True)

    def test_an_interval_under_180_seconds_is_refused(self):
        for s in (0, 30, 179):
            with self.assertRaisesRegex(land.LandError, "under 180 s"):
                self.lander(self.quota(4000), poll=s).poll_interval()
        self.assertEqual(self.lander(self.quota(4000)).poll_interval(), 180)

    def test_the_rule_is_180_seconds_and_500_calls(self):
        self.assertEqual((land.MIN_POLL_SECONDS, land.API_QUOTA_FLOOR), (180, 500))

    def test_the_quota_is_printed_and_the_floor_holds(self):
        lr = self.lander(self.quota(land.API_QUOTA_FLOOR))
        lr.check_api_quota()
        self.assertTrue(any(f"{land.API_QUOTA_FLOOR} of 5000 calls left" in x for x in lr.logged), lr.logged)
        with self.assertRaisesRegex(land.LandError, "under the floor of 500"):
            self.lander(self.quota(land.API_QUOTA_FLOOR - 1)).check_api_quota()

    def test_an_unreadable_quota_stops(self):
        for data in (None, {}, {"resources": {"core": {"remaining": "x", "limit": 5000}}}):
            with self.assertRaisesRegex(land.LandError, "cannot be read"):
                self.lander(data).check_api_quota()

    def test_a_short_interval_stops_before_reading_the_quota(self):
        lr = self.lander(None, poll=30)
        with self.assertRaisesRegex(land.LandError, "under 180 s"):
            lr.check_api_quota()


# --- the SCIP index skipped when the landed range touches none of its inputs (scripts/land-scip-inputs.txt) -----------

class ScipDecision(unittest.TestCase):
    def root(self, patterns: str | None) -> Path:
        d = Path(tempfile.mkdtemp(prefix="scip-decision-"))
        self.addCleanup(shutil.rmtree, d, True)
        if patterns is not None:
            (d / "scripts").mkdir()
            (d / land.SCIP_INPUTS).write_text(patterns, encoding="utf-8")
        return d

    def test_no_match_skips_and_says_so(self):
        skip, line = land.scip_decision(self.root("**/*.rs\nCargo.lock\n"), ["docs/a.md", ".github/workflows/ci.yml"])
        self.assertTrue(skip)
        self.assertEqual(line, "scip: skipped (0 of 2 changed files match 2 patterns)")

    def test_a_match_runs_and_names_it(self):
        skip, line = land.scip_decision(self.root("**/*.rs\n"), ["docs/a.md", "src/x.rs"])
        self.assertFalse(skip)
        self.assertEqual(line, "scip: run (matched: src/x.rs)")

    def test_fail_closed(self):
        for root, changed, why in ((self.root(None), ["docs/a.md"], "cannot be read"),
                                   (self.root("# only a comment\n"), ["docs/a.md"], "cannot be read"),
                                   (self.root("**/*.rs\n"), None, "cannot be listed"),
                                   (self.root("**/*.rs\n"), [], "changes no file")):
            skip, line = land.scip_decision(root, changed)
            self.assertFalse(skip, why)
            self.assertIn(why, line)

    def test_anchored_patterns_fail_closed(self):
        for pats in ("/src/**\n", "src/\n", "**/*.rs\ndocs/\n"):
            skip, line = land.scip_decision(self.root(pats), ["docs/a.md"])
            self.assertFalse(skip, pats)
            self.assertIn("leading or trailing /", line)

    def test_the_rust_analyzer_inputs_are_in_the_real_file(self):
        # what rust-analyzer reads besides the scripts (by hand: nothing traces rust-analyzer itself)
        pats = (REAL_ROOT / land.SCIP_INPUTS).read_text(encoding="utf-8").splitlines()
        for p in ("**/*.rs", "**/Cargo.toml", "**/Cargo.lock", "**/rust-toolchain.toml", "**/rust-toolchain",
                  "**/.cargo/**", "scripts/scip_index.sh"):
            self.assertIn(p, pats)
        for f in ("fuzz/Cargo.lock", "crates/alice-physics/Cargo.toml", ".cargo/config.toml", "build.rs"):
            self.assertFalse(land.scip_decision(REAL_ROOT, [f])[0], f)

    def test_the_real_inputs_file(self):
        skip, _ = land.scip_decision(REAL_ROOT, ["CHANGELOG.md", ".github/workflows/ci.yml", "scripts/run_unittest_shards.py"])
        self.assertTrue(skip)
        for f in ("src/lib.rs", "tests/x.rs", "Cargo.lock", "docs/MODULES.md", "scripts/land.py", "scripts/scip_reach.py"):
            self.assertFalse(land.scip_decision(REAL_ROOT, [f])[0], f)

    def test_duplicate_symbols_are_counted_only_by_their_exact_prefix(self):
        text = ("Duplicate symbols encountered:\n  Duplicate symbol: a crate/\n  Duplicate symbol: b main().\n"
                "Duplicate symbol: c\nerror: something\n")
        kept, n = land.filter_duplicate_symbols(text)
        self.assertEqual(n, 2)
        self.assertEqual(kept, ["Duplicate symbols encountered:", "Duplicate symbol: c", "error: something"])


class ScipSkipSteps(unittest.TestCase):
    """regenerate / run_checks / ci_receipt with the index skipped and not"""

    def lander(self, skip: bool, jobs=None, runs=None):
        class L(land.Lander):
            def __init__(self):
                self.scip_skipped = skip
                self.scip_dir = "/tmp/scip"
                self.remote, self.branch = "origin", "main"
                self.ran: list[tuple] = []
                self.record = []
                self.log = lambda *_: None
                self.poll_seconds = 0
                self.after_max_polls = 1
                self.written = []
                self.jobs_asked = []

            def sh(self, *cmd):
                self.ran.append(cmd)

            def scip_index(self, scip):
                self.ran.append(("scip_index", scip))

            def regenerate_public_api(self):
                self.ran.append(("public-api",))

            def check_changelog(self):
                pass

            def slug(self):
                return "o/r"

            def list_branch_runs(self, slug, ref):
                return runs or []

            def run_jobs(self, slug, run_id):
                self.jobs_asked.append(run_id)
                return jobs if jobs is not None else []

            def write_ci_receipt(self, sha):
                self.written.append(sha)

            def gh_json(self, *args):
                assert list(args) == ["api", "rate_limit"], args
                return {"resources": {"core": {"remaining": 4999, "limit": 5000, "reset": 0}}}
        return L()

    def flat(self, lr):
        return [" ".join(c) for c in lr.ran]

    def names(self, lr):
        out = []
        for c in lr.ran:
            if c[0] in ("scip_index", "public-api"):
                out.append(c[0])
            else:
                out.append(" ".join([Path(c[1]).name, *c[2:]]).replace("/tmp/scip", "S"))
        return out

    WRITERS_NO_INDEX = ["gen-oracle-status.py", "gen-wiring-status.py", "coverage_check.py --write-status"]
    CHECKS_NO_INDEX = ["readme_sync.py --check", "docs_lint.py --check", "gen-oracle-status.py --check",
                       "wiring_guard.py", "coverage_check.py"]

    def test_skipped_runs_exactly_the_steps_that_do_not_read_the_index(self):
        lr = self.lander(True)
        lr.regenerate()
        lr.run_checks()
        self.assertEqual(self.names(lr), [*self.WRITERS_NO_INDEX, "public-api", *self.CHECKS_NO_INDEX])

    def test_not_skipped_runs_every_step(self):
        lr = self.lander(False)
        lr.regenerate()
        lr.run_checks()
        self.assertEqual(self.names(lr), [
            "scip_index", "integration_levels.py --write --scip S", "scip_reach.py --write docs/integration-status.md --scip S",
            *self.WRITERS_NO_INDEX, "public-api",
            "integration_levels.py --check --scip S", "readme_sync.py --check", "docs_lint.py --check",
            "scip_reach.py --check-baseline --scip S", "gen-oracle-status.py --check", "wiring_guard.py", "coverage_check.py"])

    def wf_run(self, i, name="CI", sha="s1", conclusion="success"):
        return {"databaseId": i, "workflowName": name, "status": "completed", "conclusion": conclusion, "headSha": sha}

    def job(self, conclusion="success"):
        return {"name": land.SCIP_JOB[1], "status": "completed", "conclusion": conclusion}

    def test_receipt_requires_the_scip_job_when_skipped(self):
        lr = self.lander(True, jobs=[self.job()], runs=[self.wf_run(1), self.wf_run(2), self.wf_run(3, name="Fuzz")])
        lr.ci_receipt("ci/x", "s1")
        self.assertEqual(lr.written, ["s1"])
        self.assertEqual(lr.jobs_asked, [2])

    def test_receipt_refuses_a_missing_or_failed_scip_job(self):
        for jobs, why in (([], "absent"), ([self.job("skipped")], "completed/skipped"),
                          ([self.job("failure")], "completed/failure")):
            lr = self.lander(True, jobs=jobs, runs=[self.wf_run(1)])
            with self.assertRaisesRegex(land.LandError, why):
                lr.ci_receipt("ci/x", "s1")
            self.assertEqual(lr.written, [])

    def test_receipt_refuses_when_no_ci_run(self):
        lr = self.lander(True, jobs=[self.job()], runs=[self.wf_run(1, name="Fuzz")])
        with self.assertRaisesRegex(land.LandError, "no CI run"):
            lr.ci_receipt("ci/x", "s1")

    def test_receipt_does_not_ask_when_the_index_ran(self):
        lr = self.lander(False, jobs=[], runs=[self.wf_run(1)])
        lr.ci_receipt("ci/x", "s1")
        self.assertEqual((lr.written, lr.jobs_asked), (["s1"], []))


class ScipDecisionInALanding(Isolated):
    """decided on the range as it will land: after the rebase onto the moved main"""

    def lander(self, public: bool = True) -> FakeLander:
        class Recording(PublicLander if public else FakeLander):
            def decide_scip(self):
                super().decide_scip()
                self.calls.append(f"scip skipped={self.scip_skipped}")
        return Recording(self.r.work, "T-1")

    def inputs(self):
        # on main (another session's commit): the landed range is only the work clone's own commits
        self.r.push_upstream({land.SCIP_INPUTS: "**/*.rs\n"}, "chore: inputs")

    def prepared(self, public: bool = True) -> FakeLander:
        lr = self.lander(public)
        lr.fetch()
        lr.prepare("none")
        return lr

    def test_a_docs_only_range_skips(self):
        self.inputs()
        commit(self.r.work, {"docs/a.md": "x\n", "CHANGELOG.md": "# Changelog\n\n## [Unreleased]\n\n- start\n- a\n"},
               "docs: a")
        self.assertIn("scip skipped=True", self.prepared().calls)

    def test_a_rust_change_runs(self):
        self.inputs()
        commit(self.r.work, {"src/c.rs": "x\n", "CHANGELOG.md": "# Changelog\n\n## [Unreleased]\n\n- start\n- c\n"},
               "feat: c")
        self.assertIn("scip skipped=False", self.prepared().calls)

    CL = "# Changelog\n\n## [Unreleased]\n\n- start\n- x\n"

    def test_a_rename_out_of_the_inputs_runs(self):
        # git diff without --no-renames would list only docs/x.md and skip
        self.inputs()
        self.r.push_upstream({"src/x.rs": "fn x() {}\n"}, "feat: x")
        git(self.r.work, "pull", "-q", "--rebase", "origin", "main")
        git(self.r.work, "mv", "src/x.rs", "docs/x.md")
        commit(self.r.work, {"CHANGELOG.md": self.CL}, "docs: move x")
        self.assertIn("scip skipped=False", self.prepared().calls)

    def test_a_deleted_input_runs(self):
        self.inputs()
        git(self.r.work, "pull", "-q", "--rebase", "origin", "main")
        git(self.r.work, "rm", "-q", "src/a.rs")
        commit(self.r.work, {"CHANGELOG.md": self.CL}, "chore: drop a")
        self.assertIn("scip skipped=False", self.prepared().calls)

    def test_the_direct_lane_never_skips(self):
        # a public repository landed directly (no ci/** run): no CI scip job is read
        self.inputs()
        commit(self.r.work, {"docs/a.md": "x\n", "CHANGELOG.md": self.CL}, "docs: a")
        lr = self.lander()
        lr.direct_reason = "a direct landing for the test"
        lr.fetch()
        lr.prepare("none")
        self.assertIn("scip skipped=False", lr.calls)

    def test_a_private_repository_never_skips(self):
        # its landing reads no CI scip job
        self.inputs()
        commit(self.r.work, {"docs/a.md": "x\n", "CHANGELOG.md": self.CL}, "docs: a")
        self.assertIn("scip skipped=False", self.prepared(public=False).calls)

    def test_decided_after_the_rebase(self):
        self.inputs()
        commit(self.r.work, {"docs/a.md": "x\n", "CHANGELOG.md": "# Changelog\n\n## [Unreleased]\n\n- start\n- a\n"},
               "docs: a")
        self.r.push_upstream({"src/main_moved.rs": "y\n"}, "feat: moved")   # main's .rs change is not in the landed range
        lr = self.prepared()
        self.assertLess(lr.calls.index("rebase"), lr.calls.index("scip skipped=True"))


if __name__ == "__main__":
    unittest.main()
