#!/usr/bin/env python3
"""The interpreter the Python binding step of scripts/preflight.sh builds the wheel for, checked before
anything else runs.

The step makes a venv under the target directory, builds the wheel with the venv's maturin and installs
it with the venv's pip. maturin is given the venv's interpreter (`-i`); a `PYO3_PYTHON` in the environment
that names another version makes the extension be built for that one, and the install into the venv then
fails: on 2026-11-24 after 5.7 hours of a full run. So the full run asks here first, in seconds:

  * the interpreter the step will use runs: the venv's when the venv exists, else the `python3` that
    will make it;
  * a `PYO3_PYTHON` in the environment runs and is the same implementation and major.minor.

    binding_interpreter.py --venv TARGET/python-binding-venv     # exit 1 with the reason; 0 with one line

With `--pyo3 ROOT` it also checks that the interpreter is inside the CPython range the locked pyo3-ffi
supports (`SUPPORTED_VERSIONS_CPYTHON` in its build.rs, found with `cargo metadata`): the wheel job of
.github/workflows/python-binding.yml builds with the runner image's own python3, and when the image moved
to a Python newer than pyo3 supports (3.15 against pyo3 0.27, 2026-12) the build failed deep in pyo3-ffi.
The job asks here first and fails with the two versions. A build.rs whose range cannot be read is an
error, not a pass. `--interpreter EXE` names the interpreter to check instead of the venv's / python3.

    binding_interpreter.py --venv .venv --pyo3 . --interpreter "$py"

Author: Moroya Sakamoto
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

PROBE = "import platform, sys; print(platform.python_implementation(), sys.version_info[0], sys.version_info[1])"


class Mismatch(Exception):
    pass


def probe(exe: str) -> tuple[str, int, int]:
    """(implementation, major, minor) of an interpreter, or Mismatch when it does not run"""
    try:
        out = subprocess.run([exe, "-c", PROBE], capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.TimeoutExpired) as e:
        raise Mismatch(f"{exe} does not run ({e})") from e
    parts = out.stdout.split()
    if out.returncode != 0 or len(parts) != 3 or not parts[1].isdigit() or not parts[2].isdigit():
        raise Mismatch(f"{exe} does not answer as a Python interpreter (exit {out.returncode}: "
                       f"{(out.stderr or out.stdout).strip()[:200]})")
    return parts[0], int(parts[1]), int(parts[2])


def name(v: tuple[str, int, int]) -> str:
    return f"{v[0]} {v[1]}.{v[2]}"


def check(venv: Path, env: dict[str, str], which=shutil.which) -> str:
    """the line to print, or Mismatch"""
    mine = venv / "bin" / "python"
    if mine.exists():
        exe, role = str(mine), "the venv's interpreter"
        try:
            version = probe(exe)
        except Mismatch as e:
            raise Mismatch(f"{e}: remove {venv} (the step makes it again)") from e
    else:
        found = which("python3")
        if not found:
            raise Mismatch("no python3 on PATH to make the binding venv with")
        exe, role = found, "python3, which will make the venv"
        version = probe(exe)
    asked = env.get("PYO3_PYTHON")
    if not asked:
        return f"binding interpreter: {exe} ({name(version)}; {role}); PYO3_PYTHON is not set"
    try:
        other = probe(asked)
    except Mismatch as e:
        raise Mismatch(f"PYO3_PYTHON: {e}: unset it for this run") from e
    if other != version:
        raise Mismatch(f"PYO3_PYTHON={asked} is {name(other)} and the binding step uses {exe} ({name(version)}; "
                       f"{role}): the wheel would not install into the venv. Unset PYO3_PYTHON for this run")
    return f"binding interpreter: {exe} ({name(version)}; {role}); PYO3_PYTHON={asked} is the same version"


VERSION = r"PythonVersion\s*\{\s*major:\s*(\d+)\s*,\s*minor:\s*(\d+)\s*,?\s*\}"


def supported_range(build_rs: str) -> tuple[tuple[int, int], tuple[int, int]]:
    """(min, max) (major, minor) of `SUPPORTED_VERSIONS_CPYTHON` in a pyo3-ffi build.rs; each bound is a
    `PythonVersion { .. }` literal or the name of a `const` holding one (pyo3 0.30). Mismatch when unreadable"""
    m = re.search(r"const\s+SUPPORTED_VERSIONS_CPYTHON\s*:\s*\w+\s*=\s*\w+\s*\{(.*?)\n\};", build_rs, re.S)
    if not m:
        raise Mismatch("pyo3-ffi build.rs: no SUPPORTED_VERSIONS_CPYTHON")
    consts = {k: (int(a), int(b)) for k, a, b in
              re.findall(r"const\s+(\w+)\s*:\s*PythonVersion\s*=\s*" + VERSION, build_rs)}

    def bound(field: str) -> tuple[int, int]:
        b = re.search(rf"\b{field}:\s*(?:{VERSION}|(\w+))", m.group(1))
        if not b:
            raise Mismatch(f"pyo3-ffi build.rs: SUPPORTED_VERSIONS_CPYTHON has no {field}")
        if b.group(1):
            return int(b.group(1)), int(b.group(2))
        if b.group(3) not in consts:
            raise Mismatch(f"pyo3-ffi build.rs: {field} is {b.group(3)}, which is not a PythonVersion const")
        return consts[b.group(3)]

    return bound("min"), bound("max")


def locked_pyo3_ffi(root: Path, run=subprocess.run) -> tuple[str, Path]:
    """(version, build.rs) of the one pyo3-ffi the python feature resolves to in `root`'s Cargo.lock"""
    cmd = ["cargo", "metadata", "--format-version", "1", "--locked", "--features", "python",
           "--manifest-path", str(root / "Cargo.toml")]
    out = run(cmd, capture_output=True, text=True)
    if out.returncode != 0:
        raise Mismatch(f"cargo metadata failed (exit {out.returncode}): {out.stderr.strip()[:300]}")
    found = [p for p in json.loads(out.stdout)["packages"] if p["name"] == "pyo3-ffi"]
    if len(found) != 1:
        raise Mismatch(f"{len(found)} pyo3-ffi packages in the python build of {root} (expected 1)")
    return found[0]["version"], Path(found[0]["manifest_path"]).parent / "build.rs"


def check_pyo3(version: tuple[str, int, int], exe: str, ffi: str, build_rs: str) -> str:
    """the line to print, or Mismatch when `version` is outside pyo3-ffi's CPython range"""
    lo, hi = supported_range(build_rs)
    v = version[1:]
    if version[0] != "CPython":
        return f"pyo3 range: {exe} is {name(version)}, not CPython; pyo3-ffi {ffi}'s CPython range not applied"
    if v > hi:
        raise Mismatch(f"the interpreter {exe} is Python {v[0]}.{v[1]}, newer than pyo3-ffi {ffi} supports "
                       f"(max {hi[0]}.{hi[1]}): the runner image moved past pyo3; move pyo3 (and numpy) to a "
                       f"release whose range includes {v[0]}.{v[1]}")
    if v < lo:
        raise Mismatch(f"the interpreter {exe} is Python {v[0]}.{v[1]}, older than pyo3-ffi {ffi} supports "
                       f"(min {lo[0]}.{lo[1]})")
    return f"pyo3 range: {exe} (Python {v[0]}.{v[1]}) is inside pyo3-ffi {ffi}'s {lo[0]}.{lo[1]}..={hi[0]}.{hi[1]}"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--venv", required=True, help="the venv of the binding step (it need not exist yet)")
    ap.add_argument("--pyo3", metavar="ROOT", help="also check the interpreter against ROOT's locked pyo3-ffi")
    ap.add_argument("--interpreter", help="the interpreter of the build (default: the venv's, else python3)")
    args = ap.parse_args(argv)
    try:
        if args.interpreter:
            version = probe(args.interpreter)
            exe = args.interpreter
            print(f"binding interpreter: {exe} ({name(version)}; named by --interpreter)")
        else:
            print(check(Path(args.venv), dict(os.environ)))
            mine = Path(args.venv) / "bin" / "python"
            exe = str(mine) if mine.exists() else (shutil.which("python3") or "python3")
            version = probe(exe)
        if args.pyo3:
            ffi, build_rs = locked_pyo3_ffi(Path(args.pyo3))
            try:
                text = build_rs.read_text(encoding="utf-8")
            except OSError as e:
                raise Mismatch(f"pyo3-ffi {ffi}: {build_rs} cannot be read ({e})") from e
            print(check_pyo3(version, exe, ffi, text))
    except Mismatch as e:
        print(f"binding_interpreter: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
