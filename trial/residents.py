"""Time of each timing example before and after the change, run in turn on one machine.

Usage: residents.py <checkout before> <checkout after>

Three rounds; the one that runs first changes every round. A row is red when the middle of its
three shares (after / before) is above 1.1. Rows without a figure, or that differ in number
between the two, fail the run.
"""

import pathlib
import re
import statistics
import subprocess
import sys

ROUNDS = 3
FIGURE = re.compile(r"(?:\bmedian(?:_ms)?=|\bwith=|\| dearest )([0-9.]+)")


def rows(tree: pathlib.Path, name: str) -> list[tuple[str, float]]:
    done = subprocess.run(
        [str(tree / "target/release/examples" / name)],
        cwd=tree, capture_output=True, text=True, encoding="utf-8", check=True,
    )
    found = []
    for line in done.stdout.splitlines():
        hit = FIGURE.search(line)
        if hit and not line.startswith("BY|"):
            found.append((line[: hit.start()].rstrip("|"), float(hit.group(1))))
    return found


def main() -> int:
    trees = [pathlib.Path(arg).resolve() for arg in sys.argv[1:3]]
    names = sorted(path.stem for path in (trees[0] / "examples").glob("*_step_time.rs"))
    for tree in trees:
        for name in names:
            subprocess.run(
                ["cargo", "build", "--release", "--example", name], cwd=tree, check=True
            )
    compared = red = 0
    broken = []
    for name in names:
        rounds = []
        for turn in range(ROUNDS):
            order = (0, 1) if turn % 2 == 0 else (1, 0)
            got = {side: rows(trees[side], name) for side in order}
            rounds.append((got[0], got[1]))
        counts = {len(side) for pair in rounds for side in pair}
        if len(counts) != 1 or counts == {0}:
            broken.append(f"{name}: rows {sorted(counts)}")
            continue
        for at in range(counts.pop()):
            pairs = [(old[at][1], new[at][1]) for old, new in rounds]
            if any(old <= 0.0 for old, _ in pairs):
                broken.append(f"{name} row {at}: a time of 0")
                continue
            shares = [new / old for old, new in pairs]
            share = statistics.median(shares)
            compared += 1
            red += share > 1.1
            text = " ".join(f"{one:.3f}" for one in shares)
            label = rounds[0][0][at][0][:90]
            mark = "RED" if share > 1.1 else "ok"
            print(f"RESIDENT|{name}|{label}|before={pairs[0][0]}|after={pairs[0][1]}"
                  f"|share={share:.3f}|rounds={text}|{mark}", flush=True)
    print(f"RESIDENT rows compared {compared}, red {red}, examples {len(names)}, broken {broken}")
    return int(red > 0 or compared == 0 or bool(broken))


if __name__ == "__main__":
    sys.exit(main())
