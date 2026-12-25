#!/usr/bin/env python3
# Temporary: puts the landings of several settings of the body beside those of today's body: with
# today's step, or, for settings with a shorter step, with that same step. "today" is that first body.
# usage: cause_compare.py <summary of cause-today, -sub2 or -dt120> <summary of another setting>...
import sys

ARMS = {"pump-A": "decides", "soft-v15-A": "beside"}


def read(name):
    """The setting's name, its landings while held by hand and start as (speed, torn), and why it
    cannot be read, if so."""
    kept, names, why, closed = {arm: {} for arm in ARMS}, set(), [], []
    for line in open(name, encoding="utf-8"):
        word, *rest = line.split() or [""]
        if word == "CAUSE_START":
            names.add(rest[0])
            kept[rest[1]].setdefault(rest[2], [])
            if len(kept[rest[1]][rest[2]]) != int(rest[4]):
                why.append(f"{rest[1]} {rest[2]}: {rest[4]} landings said")
        elif word == "CAUSE":
            names.add(rest[0])
            assert rest[3] == "touch" and rest[6] == "speed" and rest[8] == "torn", line
            starts = kept[rest[1]].setdefault(rest[2], [])
            if rest[5] == "held":
                starts.append((float(rest[7]), int(rest[9])))
        elif word == "SUMMARY":
            closed.append(line.strip())
    if closed != ["SUMMARY checks held"]:
        why.append(f"{closed[0] if closed else 'the summary broke off'}")
    if len(names) != 1:
        why.append(f"settings {sorted(names)}")
    return (names.pop() if len(names) == 1 else name), kept, why


def middle(values):
    values = sorted(values)
    return (values[(len(values) - 1) // 2] + values[len(values) // 2]) / 2


def verdict(today, now):
    """`today`, `now`: (torn, landings) of each start. The share torn falls: at most half of today's
    over all, and lower in 4 of 5 starts. Same: 3/4 to 5/4 of it. More: above that."""
    (a, m), (b, n) = (map(sum, zip(*starts)) for starts in (today, now))
    lower = sum(y * k < x * l for (x, k), (y, l) in zip(today, now, strict=True))
    if 2 * b * m <= a * n and lower >= 4:
        return "falls"
    if 4 * b * m > 5 * a * n:
        return "more"
    return "same" if 4 * b * m >= 3 * a * n else "neither"


def of(torn, landings=11):
    return [(x, landings) for x in torn]


assert verdict(of([6, 6, 6, 5, 5]), of([3, 3, 3, 2, 3])) == "falls"
assert verdict(of([6, 6, 6, 5, 5]), of([3, 3, 3, 3, 3])) == "neither"
assert verdict(of([4, 4, 0, 0, 0]), of([0, 0, 0, 0, 0])) == "neither"
assert verdict(of([4, 0, 0, 0, 0]), of([3, 0, 0, 0, 0])) == verdict(of([4, 0, 0, 0, 0]), of([5, 0, 0, 0, 0])) == "same"
assert verdict(of([4, 0, 0, 0, 0]), of([6, 0, 0, 0, 0])) == "more"
# the same numbers in half as many landings are twice the share, in twice as many half of it
assert verdict(of([4, 4, 4, 4, 4], 10), of([4, 4, 4, 4, 4], 5)) == "more"
assert verdict(of([4, 4, 4, 4, 4], 10), of([4, 4, 4, 4, 4], 20)) == "falls"
assert middle([3, 1, 2]) == 2 and middle([4, 1, 2, 3]) == 2.5

(first, today, bad), *others = [read(name) for name in sys.argv[1:]]
STEPS = ("sub2", "sub4", "dt120", "dt240")
assert first in ("today", *STEPS) and others, first
for name, _, why in others:
    # one body against another with another step tells nothing about either
    if (first != "today" or "-" in name) and name.rpartition("-")[2] != first:
        why.append(f"another step than {first}")
for arm, word in ARMS.items():
    for name, kept, why in [(first, today, bad), *others]:
        why = [*why, *(f"{first}: {x}" for x in bad if name != first)]
        for whose, starts in ((name, kept[arm]), (first, today[arm])):
            if sorted(starts) != ["001", "002", "003", "004", "005"]:
                why.append(f"{whose}: starts {sorted(starts)}")
            why += [f"{whose} {seed}: no landing while held" for seed, x in sorted(starts.items()) if not x]
        if why:
            print(f"NO VERDICT {arm} ({word}) {name}: {'; '.join(dict.fromkeys(why))}")
            continue
        was, now = ([(sum(x[1] for x in starts[seed]), len(starts[seed])) for seed in sorted(starts)] for starts in (today[arm], kept[arm]))
        landings, before = ([x for starts in of_all[arm].values() for x in starts] for of_all in (kept, today))
        own, speed = (middle([x[0] for x in all_of]) for all_of in (landings, before))
        said = verdict(was, now) if sum(x for x, _ in was) else f"no verdict, {first} has no torn landing"
        fair = abs(own / speed - 1) <= 0.05
        print(
            f"COMPARED {arm} ({word}) {name}: torn {sum(x for x, _ in now)} of {len(landings)}, by start {' '.join(f'{x}/{n}' for x, n in now)};"
            f" {first} {sum(x for x, _ in was)} of {len(before)}, by start {' '.join(f'{x}/{n}' for x, n in was)}: {said};"
            f" median speed {own:.3f}, {first} {speed:.3f} m/s: {'fair' if fair else 'NOT FAIR, only the classes below count'}"
        )
        classes = {}
        for v, torn in landings:
            classes.setdefault(int(v * 10 + 1e-9), []).append(torn)
        print(f"CLASSES {arm} {name}", *(f"{k / 10:.1f}: {sum(c)}/{len(c)}" for k, c in sorted(classes.items())))
