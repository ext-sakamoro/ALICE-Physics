"""Adds the parts of the ladder up: python3 merge.py <directory>. Red if a part or a start is missing or a pair was missed."""
import collections
import pathlib
import re
import sys

here = pathlib.Path(sys.argv[1])
bad = 0
for body in ("whole", "band"):
    parts = sorted(here.glob(f"{body}-*.txt"))
    rows = collections.OrderedDict()
    hands, tops = [], collections.OrderedDict()
    missed = []
    steps = 0
    for part in parts:
        for line in part.read_text(encoding="utf-8").splitlines():
            if m := re.match(r"LINE (.+): runs (\d+) with a particle loose (\d+) with more than 2 loose (\d+) most loose (\d+) loose at the end (\d+)", line):
                old = rows.get(m[1], [0, 0, 0, 0, 0])
                new = [int(m[k]) for k in range(2, 7)]
                rows[m[1]] = [old[0] + new[0], old[1] + new[1], old[2] + new[2], max(old[3], new[3]), old[4] + new[4]]
            elif m := re.match(r".+: runs \d+, of them touching \d+, steps (\d+)$", line):
                steps += int(m[1])
            elif line.startswith("HAND "):
                hands.append(line)
            elif m := re.match(r"pairs missed (\d+)", line):
                missed.append(int(m[1]))
    print(f"BODY {body}: parts {len(parts)}, rows {len(rows)}, hands {len(hands)}, steps {steps}, starts per row {sorted({v[0] for k, v in rows.items() if k.startswith('ladder ')})}, pairs missed {missed}")
    ladder = {k: v for k, v in rows.items() if k.startswith("ladder ")}
    if steps == 0 or len(parts) != 5 or missed != [0] * 5 or len(hands) != 80 or len(ladder) != 162 or any(v[0] != 20 for v in ladder.values()):
        bad += 1
        print("  INCOMPLETE")
    print("\n".join(f"  {k}: runs {v[0]} loose {v[1]} over 2 {v[2]} most {v[3]} at the end {v[4]}" for k, v in rows.items()))
    print("\n".join("  " + h for h in sorted(hands)))
sys.exit(bad)
