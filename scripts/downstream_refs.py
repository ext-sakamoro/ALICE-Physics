#!/usr/bin/env python3
"""The commit of each downstream consumer that scripts/downstream_check.sh builds.

By default each consumer (ALICE-SDF, ALICE-LOL, ALICE-TRT) is placed at its main. A
change here that breaks a consumer on purpose (a signature of a major release) cannot
land green that way: the consumer cannot change first, since its main builds against
this repository's main. .github/downstream-refs names, for such a consumer, the branch
of the consumer that carries its side of the change:

    # comment
    <layout> <branch>          layout: sdf, lol or trt

so the check builds this change against that branch. Once this repository has landed,
the consumer lands its branch on its main and the line is removed. A line cannot be left
behind: when the named branch is already contained in the consumer's main, the check
fails and asks for the line to be removed.

    python3 scripts/downstream_refs.py ref <layout> [--file F]
        prints the branch for the layout, or `main` when the file names none
    python3 scripts/downstream_refs.py landed <layout> <git dir> [--file F]
        for a layout the file names: exit 1 when the branch's tip (refs/remotes/origin/<branch>
        in the git dir) is already an ancestor of refs/remotes/origin/main, or every patch of
        the branch is in main (git cherry: a branch rebased onto a main that moved), 0 when
        not; a shallow git dir cannot tell and fails (exit 2);
        nothing to check (exit 0) for a layout the file does not name
    python3 scripts/downstream_refs.py --check [--file F]
        reads the file and fails on a malformed line

A malformed file (a layout not known, a layout named twice, `main` named, a branch name
with characters other than letters, digits and `._/-`) fails every command (exit 2).

Author: Moroya Sakamoto
"""
from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FILE = ROOT / ".github" / "downstream-refs"
LAYOUTS = ("sdf", "lol", "trt")
BRANCH = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._/-]*$")


class RefsError(Exception):
    pass


def read(path: Path = FILE) -> dict[str, str]:
    """layout -> branch, from the file (an absent file names nothing)"""
    if not path.exists():
        return {}
    refs: dict[str, str] = {}
    for n, raw in enumerate(path.read_text(encoding="utf-8").split("\n"), 1):
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) != 2:
            raise RefsError(f"{path.name}:{n}: want <layout> <branch>, got {raw!r}")
        layout, branch = parts
        if layout not in LAYOUTS:
            raise RefsError(f"{path.name}:{n}: layout {layout!r} is not one of {', '.join(LAYOUTS)}")
        if layout in refs:
            raise RefsError(f"{path.name}:{n}: layout {layout} is named twice")
        if branch == "main":
            raise RefsError(f"{path.name}:{n}: {layout} at main is the default; remove the line")
        if not BRANCH.match(branch) or ".." in branch:
            raise RefsError(f"{path.name}:{n}: {branch!r} is not a branch name this check takes")
        refs[layout] = branch
    return refs


def ref(layout: str, path: Path = FILE) -> str:
    if layout not in LAYOUTS:
        raise RefsError(f"layout {layout!r} is not one of {', '.join(LAYOUTS)}")
    return read(path).get(layout, "main")


def landed(layout: str, git_dir: Path, path: Path = FILE) -> str | None:
    """the reason the line of `layout` must go (its branch is in main), or None"""
    branch = read(path).get(layout)
    if branch is None:
        return None

    def rev(name: str) -> str:
        r = subprocess.run(["git", "-C", str(git_dir), "rev-parse", "--verify", "--quiet", name + "^{commit}"],
                           capture_output=True, text=True)
        if r.returncode != 0:
            raise RefsError(f"{git_dir}: {name} is not fetched")
        return r.stdout.strip()

    shallow = subprocess.run(["git", "-C", str(git_dir), "rev-parse", "--is-shallow-repository"],
                             capture_output=True, text=True)
    if shallow.returncode != 0 or shallow.stdout.strip() != "false":
        raise RefsError(f"{git_dir}: a shallow repository cannot tell whether {branch} is in main")
    tip, main = rev(f"refs/remotes/origin/{branch}"), rev("refs/remotes/origin/main")
    r = subprocess.run(["git", "-C", str(git_dir), "merge-base", "--is-ancestor", tip, main])
    if r.returncode == 0:
        return (f"{layout}: {branch} ({tip[:12]}) is already in main ({main[:12]}): "
                f"remove its line from .github/downstream-refs")
    if r.returncode != 1:
        raise RefsError(f"{git_dir}: git merge-base failed ({r.returncode})")
    # a branch rebased or cherry-picked onto a main that moved: every patch of it is in main
    c = subprocess.run(["git", "-C", str(git_dir), "cherry", main, tip], capture_output=True, text=True)
    if c.returncode != 0:
        raise RefsError(f"{git_dir}: git cherry failed ({c.returncode})")
    marks = [line[:1] for line in c.stdout.splitlines() if line.strip()]
    if marks and all(m == "-" for m in marks):
        return (f"{layout}: every patch of {branch} ({tip[:12]}, {len(marks)} commit(s)) is already in "
                f"main ({main[:12]}): remove its line from .github/downstream-refs")
    return None


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", type=Path, default=FILE)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("command", nargs="?", choices=("ref", "landed"))
    ap.add_argument("layout", nargs="?")
    ap.add_argument("git_dir", nargs="?", type=Path)
    a = ap.parse_args(argv)
    try:
        if a.check:
            refs = read(a.file)
            print(f"downstream_refs: {len(refs)} consumer(s) at a branch: "
                  + (", ".join(f"{k}={v}" for k, v in refs.items()) or "all at main"))
            return 0
        if a.command == "ref" and a.layout:
            print(ref(a.layout, a.file))
            return 0
        if a.command == "landed" and a.layout and a.git_dir:
            why = landed(a.layout, a.git_dir, a.file)
            if why:
                print(f"error: {why}", file=sys.stderr)
                return 1
            return 0
        ap.error("want ref <layout>, landed <layout> <git dir> or --check")
    except RefsError as e:
        print(f"error: downstream_refs: {e}", file=sys.stderr)
        return 2
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
