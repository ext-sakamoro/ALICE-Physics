"""Counts the waves: python3 wave_count.py <directory> <pull>:<start>,<start>.. .. ; every runs.jsonl under it, body "band",
rows that decide. Red if a start, a row or a run is missing or there twice. Says which runs of each pull break; it does not
know which of them a hand can make, so it never says that a pull is over."""
import json
import pathlib
import re
import sys

from rows import DECIDING, SETTINGS, too_high

here = pathlib.Path(sys.argv[1])
asked = {int(p): [int(s) for s in starts.split(",")] for p, starts in (a.split(":") for a in sys.argv[2:])}
assert asked and all(len(s) == len(set(s)) for s in asked.values())
runs, never, red, beside = {}, set(), [], 0
for file in sorted(here.rglob("runs.jsonl")):
    if "films" in file.relative_to(here).parts:
        continue
    for text in file.read_text(encoding="utf-8").splitlines():
        r = json.loads(text)
        pull, start = int(r["pull"]), r["start"]
        m = None if "never" in r else re.fullmatch(r"(?:pull )?(.+?)(?:, form the middle, cut (?:acted|idle))?, taps (none|above|any side), clock (\d)", r["scene"])
        row = r["never"] if "never" in r else m[1]
        if r["body"] != "band" or row not in DECIDING:
            beside += 1
            continue
        if start not in asked.get(pull, ()):
            red.append(f"not asked for: {pull} start {start} {row}")
        key = (pull, start, row) if "never" in r else (pull, start, row, (m[2], int(m[3])))
        if key in runs or key in never:
            red.append(f"twice: {key}")
        if "never" in r:
            never.add(key)
            continue
        runs[key] = r
        # let go at the floor it may not touch it again
        if r["soft"] or not r["drawn"] or not (r["touches"] or r["on_floor"]):
            red.append(f"{key}: soft landing {r['soft']}, drawn {r['drawn']}, touches {len(r['touches'])}")
for pull, starts in asked.items():
    for start in starts:
        for row in DECIDING:
            there, gone = [s for s in SETTINGS if (pull, start, row, s) in runs], (pull, start, row) in never
            if there != ([] if gone else SETTINGS):
                red.append(f"{pull} start {start:02} {row}: {len(there)} runs{' beside never reached' if gone else ''}")
print(f"READ {len(runs)} runs that were asked for, {len(never)} rows never reached, {beside} lines of other rows or the other body left out")
if not runs:
    red.append("no run at all")
for pull, starts in asked.items():
    ends = 0
    for start in starts:
        mine = [(k, r) for k, r in runs.items() if k[:2] == (pull, start)]
        of = [(k, r) for k, r in mine if not too_high(k[2], r["top"])]
        if not of:
            continue
        torn = [k for k, r in of if r["broken"] or r["outside"]]
        many = [k for k, r in of if r["over"]]
        loose = [k for k, r in of if r["end"]]
        ends += len(set(torn) | set(many) | set(loose))
        print(f"START {pull} {start:02}: runs that decide {len(of)}, too high {len(mine) - len(of)}, rows never reached {sum(k[:2] == (pull, start) for k in never)}; not in one piece {len(torn)} runs, {sum(len(r['broken']) + len(r['outside']) for _, r in of)} steps; more than 2 away {len(many)} runs, most {max(r['most'] for _, r in of)}; away at the end {len(loose)} runs; fastest to the floor {max((t[1] for _, r in of for t in r['touches']), default=0.0):.4f} m/s")
        for k in sorted(set(torn) | set(many) | set(loose)):
            r = runs[k]
            print(f"  FAILS {k[2]}, taps {k[3][0]}, clock {k[3][1]}: not in one piece in steps {(r['broken'] + r['outside'])[:12]}, most away {r['most']}, more than 2 in {r['over']} steps, at the end {r['end']}")
    print(f"PULL {pull}, starts {starts}: {ends} runs break{', whether a hand can make one of them is marked apart' if ends else '; no word before all 20 starts and the pumping'}")
for why in red:
    print("RED", why)
print("SUMMARY", f"RED {len(red)}" if red else "complete")
sys.exit(bool(red))
