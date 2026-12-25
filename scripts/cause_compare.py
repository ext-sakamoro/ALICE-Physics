#!/usr/bin/env python3
# Temporary: puts the landings of several settings of the body beside those of today's.
# usage: cause_compare.py <summary of cause-today> <summary of another setting>...
import re
import sys


def read(name):
    """The setting's name and its landings while held: by hand and start, (speed, torn)."""
    kept, names = {}, set()
    for line in open(name, encoding="utf-8"):
        if line.startswith("CAUSE "):
            _, setting, arm, seed, _, _, how, _, speed, _, torn = line.split()[:11]
            names.add(setting)
            if how == "held":
                kept.setdefault(arm, {}).setdefault(seed, []).append((float(speed), int(torn)))
        if line.startswith("SUMMARY ") and line.strip() != "SUMMARY checks held":
            print(f"NOT TO BE READ {name}: {line.strip()}")
    assert len(names) == 1 and set(kept) == {"pump-A", "soft-v15-A"}, (name, names, set(kept))
    assert all(len(starts) == 5 for starts in kept.values()), name
    return names.pop(), kept


def middle(values):
    values = sorted(values)
    return (values[(len(values) - 1) // 2] + values[len(values) // 2]) / 2


def verdict(today, now):
    """`today`, `now`: torn landings of each start. Falls: at most half, and fewer in 4 of 5 starts."""
    a, b = sum(today), sum(now)
    if a and 2 * b <= a and sum(y < x for x, y in zip(today, now, strict=True)) >= 4:
        return "falls"
    return "same" if 3 * a <= 4 * b <= 5 * a else "neither"


assert verdict([6, 6, 6, 5, 5], [3, 3, 3, 2, 3]) == "falls" and verdict([6, 6, 6, 5, 5], [3, 3, 3, 3, 3]) == "neither"
assert verdict([4, 4, 0, 0, 0], [0, 0, 0, 0, 0]) == "neither" and verdict([4, 0, 0, 0, 0], [3, 0, 0, 0, 0]) == "same"
assert verdict([4, 0, 0, 0, 0], [5, 0, 0, 0, 0]) == "same" and verdict([4, 0, 0, 0, 0], [6, 0, 0, 0, 0]) == "neither"
assert middle([3, 1, 2]) == 2 and middle([4, 1, 2, 3]) == 2.5

(first, today), *others = [read(name) for name in sys.argv[1:]]
assert first == "today" and others, first
for arm, word in (("pump-A", "decides"), ("soft-v15-A", "beside")):
    was = [sum(x[1] for x in today[arm][seed]) for seed in sorted(today[arm])]
    speed = middle([x[0] for starts in today[arm].values() for x in starts])
    for name, kept in [(first, today), *others]:
        assert sorted(kept[arm]) == sorted(today[arm])
        now = [sum(x[1] for x in kept[arm][seed]) for seed in sorted(kept[arm])]
        landings = [x for starts in kept[arm].values() for x in starts]
        own = middle([x[0] for x in landings])
        fair = abs(own / speed - 1) <= 0.05
        print(
            f"COMPARED {arm} ({word}) {name}: torn {sum(now)} of {len(landings)}, by start {now}, today {sum(was)}, by start {was}:"
            f" {verdict(was, now)}; median speed {own:.3f}, today {speed:.3f} m/s: {'fair' if fair else 'NOT FAIR, only the classes below count'}"
        )
        classes = {}
        for v, torn in landings:
            classes.setdefault(int(v * 10 + 1e-9), []).append(torn)
        print(f"CLASSES {arm} {name}", *(f"{k / 10:.1f}: {sum(c)}/{len(c)}" for k, c in sorted(classes.items())))
