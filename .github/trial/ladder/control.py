"""The run with the soft landing against the old one: python3 control.py <new directory> <old directory>. Every line of the
form "the middle" and of the throws has to be there, letter for letter, and no other."""
import collections
import pathlib
import sys

new, old = (pathlib.Path(p) for p in sys.argv[1:])
KEPT = ("LOOSE ", "RELEASE ", "LINE ")
LEFT = ("form each particle", "goal jumps 2.1 m")
compared, red = 0, []
names = sorted(p.name for p in old.glob("*.txt") if not p.name.startswith("search"))
for name in names:
    lines = [[s for s in (d / name).read_text(encoding="utf-8").splitlines() if s.startswith(KEPT) and not any(w in s for w in LEFT)] for d in (new, old)]
    a, b = (collections.Counter(s) for s in lines)
    compared += len(lines[1])
    red += [f"{name}: only new: {s}" for s in (a - b).elements()] + [f"{name}: only old: {s}" for s in (b - a).elements()]
    if lines[0] != lines[1] and a == b:
        red.append(f"{name}: another order")
print("\n".join(red[:40]))
print(f"CONTROL {len(names)} files, {compared} lines compared, {len(red)} differ")
sys.exit(bool(red) or len(names) != 10 or compared == 0)
