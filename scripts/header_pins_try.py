# Temporary: runs the tests whose pins hold the identifier's header; `check` asks that they pass, `move` puts the printed values in place of the old ones.
import pathlib, re, subprocess, sys

TAG = "bdb72ddc"
FILES = ["analytic_buoyancy_zone_participant", "analytic_nbody_participant", "analytic_rope_participant", "analytic_vehicle_participant", "analytic_wind_zone_participant", "input_log", "participant_semantics_id", "soft_letters_oracle", "state_digest"]
HEX = r"[0-9a-f]{64}"


def run():
    a = ["cargo", "test", "--profile", "ci-test", "--no-fail-fast"]
    for f in FILES:
        a += ["--test", f]
    r = subprocess.run(a, capture_output=True, text=True)
    t = r.stdout + r.stderr
    ran = [int(x) + int(y) for x, y in re.findall(r"test result: \w+\. (\d+) passed; (\d+) failed", t)]
    assert len(ran) == len(FILES) and min(ran) > 0, (ran, t[-3000:])
    return t, re.findall(r"^test (\S+) \.\.\. FAILED", t, re.M)


texts = {p: p.read_text(encoding="utf-8") for p in [pathlib.Path(f"tests/{f}.rs") for f in FILES] + [pathlib.Path("tests/js/bindings.test.mjs")]}
# only a value written under a comment of the last move may change
allowed = {}
for p, t in texts.items():
    lines = t.split("\n")
    for i, l in enumerate(lines):
        if TAG in l and "re-pinned" in l:
            v = re.search(HEX, lines[i + 1])
            if v:
                allowed.setdefault(v[0], set()).add(p)
            else:
                print("BY HAND", p, lines[i + 1])
print(len(allowed), "values under a comment of the last move", sum(map(len, allowed.values())), "places")
moved = {}
for turn in range(8):
    t, failed = run()
    print("TURN", turn, "failed", failed, flush=True)
    if not failed or sys.argv[1] == "check":
        break
    new = 0
    for a, b in re.findall(rf"left: \W*({HEX})\W*\n\s*right: \W*({HEX})", t):
        old, value = (a, b) if a in allowed else (b, a)
        if old in allowed and old not in moved:
            moved[old], new = value, new + 1
    for p, text in texts.items():
        for old, value in moved.items():
            text = text.replace(old, value)
        p.write_text(text, encoding="utf-8")
    if not new:
        break
for a, b in moved.items():
    print("MOVED", a, b, *(str(p) for p in allowed[a]))
print("LEFT", *(a for a in allowed if a not in moved))
if failed:
    print(*re.findall(r"panicked at.*\n(?:.*\n){0,4}", t), sep="\n")
    raise SystemExit("red")
