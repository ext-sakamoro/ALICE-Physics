"""Ten targets through the real parts and the join, then three planted faults, each red for its own reason."""
import contextlib, io, json, shutil, sys
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
import suite_parts as sp  # noqa: E402

cm = sp.cm
NONE = ["determinism_golden_coverage", "fix128_one_product_definition", "float_environment", "law_check_cast",
        "law_g7_boundaries", "test_profile_checks"]
CUT = ["analytic_neural_wiring", "c_world_fault_codes"]
PLAIN = ["analytic_physics", "analytic_far_shape_raycast"]
out = ROOT / "target" / "trial"


def part(names, name, *patches):
    d = out / name
    shutil.rmtree(d, ignore_errors=True)
    d.mkdir(parents=True)
    log = io.StringIO()
    with contextlib.ExitStack() as st, contextlib.redirect_stdout(log):
        st.enter_context(mock.patch.object(cm, "list_targets", return_value=names))
        for p in patches:
            st.enter_context(p)
        rc = sp.coverage_part(1, 1, d / "p.json", 4)
    print(f"== {name}: rc {rc}\n{log.getvalue()}", flush=True)
    return rc, log.getvalue(), d


def join(names, d):
    log = io.StringIO()
    with mock.patch.object(sp, "metadata_targets", return_value=[*names, sp.DOC]), contextlib.redirect_stdout(log):
        rc = sp.join_coverage(d, d.parent / f"{d.name}.txt")
    print(f"== join of {d.name}: rc {rc}\n{log.getvalue()}", flush=True)
    return rc, log.getvalue()


bad = []


def want(what, ok):
    print(("ok   " if ok else "WRONG ") + what, flush=True)
    if not ok:
        bad.append(what)


names = sorted(NONE + CUT + PLAIN)
rc, _, d = part(names, "whole")
got = json.loads((d / "p.json").read_text(encoding="utf-8"))["targets"]
want("the ten are measured", rc == 0 and sorted(got) == names)
want("the six run no line of the crate", sorted(t for t in got if "outside" in got[t]) == NONE)
want("the two are cut out", sorted(t for t in got if "no_code" in got[t]) == CUT)
want("the two ordinary ones have lines", all(got[t]["line_sets"] for t in PLAIN))
rc, text = join(names, d)
want("the join is green and counts them", rc == 0 and "2 cut out by their cfg, 6 whose tests run none" in text)

# 1: the filter takes everything, so an ordinary target exports nothing
real = cm.files_of
rc, text, _ = part(["analytic_physics"], "export-lost",
                   mock.patch.object(cm, "files_of", side_effect=[real("", "/"), mock.DEFAULT], wraps=real))
want("an export that lost its lines is red", rc == 1 and "::error::analytic_physics: the export lost the lines of" in text)
# 2: the profile shows no line of the target's own source
with_none = lambda lcov, root: {**real(lcov, root), "hits": {}}
rc, text, _ = part(["law_check_cast"], "own-source-not-run", mock.patch.object(cm, "files_of", side_effect=with_none))
want("no line of the own source is red", rc == 1 and "::error::law_check_cast: no line of the crate, 1 test(s) passed, 0 line(s)" in text)
# 3: the proof is missing from the record
cut = out / "proof-missing"
shutil.rmtree(cut, ignore_errors=True)
cut.mkdir()
whole = json.loads((d / "p.json").read_text(encoding="utf-8"))
del whole["targets"]["float_environment"]["outside"]
(cut / "p.json").write_text(json.dumps(whole), encoding="utf-8")
rc, text = join(names, cut)
want("a record without the proof is red", rc == 1 and "float_environment: has no line of the crate, and neither" in text
     and "1 problem(s)" in text)
print(f"{8 - len(bad)} of 8 as expected")
sys.exit(bool(bad))
