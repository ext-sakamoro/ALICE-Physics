#!/usr/bin/env python3
"""Compare the crate's Lennard-Jones law with the figures NIST publishes for four configurations.

The archive with the configurations is not in this repository. This fetches it, checks its
sha256 against the pinned one, takes out the four files, and runs examples/nist_lj_figures.rs,
which holds the published figures and compares energy and virial.

  python3 scripts/nist_lj_figures.py [--archive FILE]      FILE instead of a fetch

exit 0  all eight figures were compared and agree
     1  compared, and the law is off (or the program did not say that it compared all eight)
     3  NOT COMPARED: no archive, or one with another sum. This is no pass.
"""
import argparse
import hashlib
import io
import subprocess
import sys
import tarfile
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
URL = "https://www.nist.gov/document/ljsampleconfigurations-targz"
SHA256 = "3082426689d384196295709961056c7b833c6e525fd890b8eb3933cb1ea100ba"
FILES = [f"lj_sample_config_periodic{k}.txt" for k in (1, 2, 3, 4)]
MOST_BYTES = 1 << 20
DONE = "compared 8 figures, 8 agree, 8 missed with sigma off by 1/1000"
TRIES = 3


class NotCompared(Exception):
    """There is nothing to compare with."""


def fetch(wait: float = 20.0) -> bytes:
    said = ""
    for n in range(TRIES):
        if n:
            time.sleep(wait)
        try:
            ask = urllib.request.Request(URL, headers={"User-Agent": "physics-reference-check"})
            with urllib.request.urlopen(ask, timeout=60) as answer:
                return answer.read(MOST_BYTES + 1)
        except (urllib.error.URLError, OSError) as e:
            said = f"{type(e).__name__}: {e}"
            print(f"try {n + 1} of {TRIES}: {said}", flush=True)
    raise NotCompared(f"the archive could not be fetched ({said})")


def unpack(archive: bytes, to: Path) -> None:
    """The four files, by name, only from the archive with the pinned sum."""
    got = hashlib.sha256(archive).hexdigest()
    if got != SHA256:
        raise NotCompared(f"the archive has the sum {got}, pinned is {SHA256}")
    with tarfile.open(fileobj=io.BytesIO(archive), mode="r:gz") as tar:
        members = {m.name.removeprefix("./"): m for m in tar.getmembers() if m.isfile()}
        for name in FILES:
            if name not in members:
                raise NotCompared(f"{name} is not in the archive")
            data = tar.extractfile(members[name])
            assert data is not None  # a regular file, by the filter above
            (to / name).write_bytes(data.read())


def compare(directory: Path) -> int:
    run = subprocess.run(
        ["cargo", "run", "--locked", "--release", "--example", "nist_lj_figures", "--", str(directory)],
        cwd=ROOT, stdout=subprocess.PIPE, encoding="utf-8", check=False,
    )
    print(run.stdout, end="", flush=True)
    if run.returncode != 0:
        return 1
    if DONE not in run.stdout.splitlines():
        print("the program ended well without saying that it compared all eight figures")
        return 1
    return 0


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--archive", type=Path)
    args = parser.parse_args(argv)
    with tempfile.TemporaryDirectory(prefix="nist-lj-") as tmp:
        try:
            unpack(args.archive.read_bytes() if args.archive else fetch(), Path(tmp))
        except (NotCompared, OSError) as e:
            print(f"NOT COMPARED: {e}")
            return 3
        return compare(Path(tmp))


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
