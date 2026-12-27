"""One row or one run of the program for the body "band", and a run made once more with every particle's place kept."""
import json
import pathlib
import re
import subprocess


def ladder(to, pull, picks, start, *rest):
    """The program for one row, or for one run whose places are kept; its lines go beside its output."""
    done = subprocess.run(["./ladder", f"{start}-{start}", "band", str(to), "bare", picks, *rest, "--pull", str(pull), "--brake", "off"], check=False, capture_output=True, text=True)
    to.mkdir(parents=True, exist_ok=True)
    (to / "said.txt").write_text(done.stdout + done.stderr, encoding="utf-8")
    for word in (f"WAY pull {pull} brake off", "PLANT start", "FALLS start", "pairs missed 0\n"):
        assert done.returncode == 0 and word in done.stdout, f"{to}: rc {done.returncode}, looked for {word!r}\n{done.stderr[-600:]}"
    return (to / "runs.jsonl").read_text(encoding="utf-8").splitlines()


def film(pull, picks, start, line):
    """The run of `line` again, its places kept; it has to give the same line. The bytes of the places."""
    scene = json.loads(line)["scene"]
    to = pathlib.Path("films") / f"{pull}-band-{start:02}" / re.sub(r"[^a-z0-9.]+", "-", scene.lower())
    again = ladder(to, pull, picks, start, "film", scene)
    assert again == [line], f"{scene}: the run with its places kept is another one"
    places = list(to.glob("*.f32"))
    assert len(places) == 1, (scene, len(places))
    return places[0].stat().st_size


def settings(scene):
    """The kind of taps and their clock."""
    m = re.search(r"taps (none|above|any side), clock (\d)$", scene)
    return m[1], int(m[2])


def row_of(scene):
    return re.fullmatch(r"(?:pull )?(.+?)(?:, form the middle, cut (?:acted|idle))?, taps (?:none|above|any side), clock \d", scene)[1]


def fails(r):
    return bool(r["broken"] or r["outside"] or r["over"] or r["end"])
