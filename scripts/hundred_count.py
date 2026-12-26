#!/usr/bin/env python3
# Temporary: counts the pieces of the drawn surface in every step of every recording, keeps the steps
# worth looking at, and takes the rest away.
# usage: hundred_count.py <counter> <log> <places> <recordings expected>
# A recording is NAME.f32 with the places of every step (250 x 3 little-endian f32, cm), NAME.steps with
# the numbers of those steps and NAME.f64 with 14 numbers a step.
import concurrent.futures
import hashlib
import os
import pathlib
import re
import subprocess
import sys

FRAME, LINE, AWAY = 250 * 12, 14 * 8, 2


def read(text):
    """(step, away, pieces, largest, others, pieces at .5 cm or None, its largest, its others) a line."""
    return [tuple(None if w == "-" else int(w) for w in line.split()) for line in text.splitlines()]


def whole(rows, frames):
    """Every step is there once, in order, and is read at both spacings where the rule asks for it."""
    return (
        frames > 0
        and [r[0] for r in rows] == list(range(frames))
        and all(len(r) == 8 for r in rows)
        and all(r[5] is not None for r in rows if r[2] != 1 or r[1] or r[0] % 10 == 0)
    )


def differ(rows):
    return any(r[5] is not None and r[5] != r[2] for r in rows)


def pieces(row):
    """The number that holds: at .5 cm where it was read there."""
    return row[2] if row[5] is None else row[5]


def longest(rows):
    """The longest row of steps with a particle away."""
    best = now = 0
    for r in rows:
        now = now + 1 if r[1] else 0
        best = max(best, now)
    return best


def lost(rows):
    """More than two particles away at one time, or one at the end."""
    return max(r[1] for r in rows) > AWAY or rows[-1][1] > 0


def kept(rows):
    return [r[0] for r in rows if r[2] != 1 or r[5] not in (None, 1) or r[1] or r[0] % 10 == 0]


def row(step, away=0, coarse=1, fine=None):
    return (step, away, coarse, 9, 0, fine, None if fine is None else 9, None if fine is None else 0)


GOOD = [row(0, fine=1), *(row(n) for n in range(1, 10)), row(10, fine=1), row(11)]
assert whole(GOOD, 12) and not whole(GOOD, 13) and not whole([], 0) and not whole(GOOD[1:], 11)
assert not whole([*GOOD[:4], row(4, away=1), *GOOD[5:]], 12) and not whole([*GOOD[:4], row(4, coarse=2), *GOOD[5:]], 12)
assert not whole([row(0), *GOOD[1:]], 12)
assert not differ(GOOD) and differ([row(0, coarse=2, fine=1)]) and pieces(row(0, coarse=2, fine=1)) == 1
assert pieces(row(1, coarse=2)) == 2 and pieces(row(0, fine=0)) == 0
assert longest([row(n, away=a) for n, a in enumerate([1, 0, 1, 2, 1, 0])]) == 3
assert not lost([row(0, 2), row(1)]) and lost([row(0, 3), row(1)]) and lost([row(0), row(1, 1)])
assert kept([row(0, fine=1), row(1), row(2, away=1, fine=1), row(3, coarse=2, fine=1), row(4), row(5, fine=2)]) == [0, 2, 3, 5]


def main():
    counter, log, places, expected = os.path.abspath(sys.argv[1]), pathlib.Path(sys.argv[2]), pathlib.Path(sys.argv[3]), int(sys.argv[4])
    files = sorted(places.glob("*.f32"))
    red, over, steps_read = [], [], 0
    if not files or len(files) != expected:
        red.append(f"{len(files)} recordings, not {expected}")

    def run(file, *how):
        return read(subprocess.run([counter, str(file), *how], capture_output=True, text=True, check=True).stdout)

    # the program's own tears: the arm and the start in the line, the steps and the particles outside
    told = {}
    for line in log.read_text(encoding="utf-8").splitlines():
        if line.startswith(("ROAM ", "RUN ")):
            word = line.split()
            name = ("roam-" if word[0] == "ROAM" else "") + f"{word[1]}-{word[2]}"
            torn = re.search(r" torn_steps \[(.*?)\] ", line)[1]
            sizes = re.search(r" torn_sizes \[(.*?)\] let_go", line)[1]
            told[name] = dict(zip(map(int, re.findall(r"\d+", torn)), (int(b) for b in re.findall(r", (\d+)\)", sizes)), strict=True))

    def one(file):
        size, bad = file.stat().st_size, []
        frames = size // FRAME
        if size % FRAME or file.with_suffix(".f64").stat().st_size != frames * LINE:
            bad.append("places and lines of another length")
        if file.with_suffix(".steps").read_text(encoding="utf-8").split() != [str(n) for n in range(frames)]:
            bad.append("a step is missing")
        with file.open("rb") as f:
            digest = hashlib.file_digest(f, "sha256").hexdigest()
        rows = run(file)
        fine = whole(rows, frames) and differ(rows)
        if fine:
            rows = run(file, "fine")
            if any(r[5] is None for r in rows):
                bad.append("a step was not read again")
        if not whole(rows, frames):
            return file, digest, rows, fine, [*bad, f"{len(rows)} lines for {frames} steps"]
        if told.get(file.stem) != {r[0]: r[1] for r in rows if r[1]}:
            bad.append("the particles away are not those of the program that moved them")
        return file, digest, rows, fine, bad

    with concurrent.futures.ThreadPoolExecutor(os.cpu_count()) as pool:
        for file, digest, rows, fine, bad in pool.map(one, files):
            red += [f"{file.stem}: {b}" for b in bad]
            if bad:
                print(f"COUNT {file.stem} sha256 {digest} not read: {'; '.join(bad)}")
                continue
            steps_read += len(rows)
            many = [r[0] for r in rows if pieces(r) != 1]
            away = max(r[1] for r in rows)
            print(
                f"COUNT {file.stem} sha256 {digest} steps {len(rows)} all_at_half_cm {fine} not_one {len(many)} {many[:20]}"
                f" away_steps {sum(r[1] > 0 for r in rows)} most_away {away} longest_away {longest(rows)} away_at_the_end {rows[-1][1]}"
                f" kept {len(kept(rows))}"
            )
            if many:
                over.append(f"{file.stem} not one piece")
            if lost(rows):
                over.append(f"{file.stem} lost")
            file.with_suffix(".pieces").write_text("".join(" ".join("-" if w is None else str(w) for w in r) + "\n" for r in rows), encoding="utf-8")

    # the count sees two pieces where there are two: every particle on one side of the middle moved away
    if files:
        rows = run(files[0], "plant")
        fewest = min((min(r[2], pieces(r)) for r in rows), default=0)
        print(f"PLANT {files[0].stem} steps {len(rows)} fewest pieces {fewest}")
        if len(rows) != files[0].stat().st_size // FRAME or fewest < 2:
            red.append("the plant is not seen")

    # only now, after everything was read: the steps kept, under the same name
    for file in files:
        table = file.with_suffix(".pieces")
        if not table.exists():
            continue
        keep, part = kept(read(table.read_text(encoding="utf-8"))), file.with_suffix(".part")
        with file.open("rb") as f, part.open("wb") as out:
            for n in keep:
                f.seek(n * FRAME)
                out.write(f.read(FRAME))
        assert part.stat().st_size == len(keep) * FRAME
        part.replace(file)
        file.with_suffix(".steps").write_text("".join(f"{n}\n" for n in keep), encoding="utf-8")
    print("PIECES", "OVER: " + "; ".join(over) if over else "one piece in every step, none lost")
    print("COUNTED", "NOT TO BE READ: " + "; ".join(red) if red else f"{len(files)} recordings, {steps_read} steps")
    sys.exit(bool(red))


main()
