#!/usr/bin/env python3
"""Tests for scripts/ci_load_check.py (one rule per case)."""

from __future__ import annotations

import shutil
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ci_load_check as cl  # noqa: E402

QD = """name: Quality Deep
on:
  schedule:
    - cron: '0 18 * * 0'
  workflow_dispatch:
concurrency:
  group: ${{ github.workflow }}
  cancel-in-progress: false
jobs:
  mutants:
    strategy:
      max-parallel: 4
"""
TWO = """name: X
on:
  push:
    branches: [main, 'ci/**']
concurrency:
TWO_CONC_HEREjobs:
  changes:
    steps:
      - run: python3 scripts/changed_paths.py decide --patterns-file .github/paths/NAME.txt
  heavy:
    needs: changes
    if: needs.changes.outputs.run == 'true'
    steps:
      - run: echo heavy
  other:
    needs: changes
    if: needs.changes.outputs.run == 'true'
    steps:
      - run: echo other
  gate:
    if: always()
    needs: [changes, heavy, other]
"""
GATE = "src/solver.rs\nCargo.toml\n.github/paths/unsafe-and-parallel.txt\n"


PER_REF_GROUP = ("${{ github.workflow }}-${{ github.event_name == 'workflow_dispatch' && format('dispatch-{0}', github.run_id) "
                 "|| (github.ref == 'refs/heads/main' && github.sha || github.ref) }}")
PER_REF_CONC = (
    f"  group: {PER_REF_GROUP}\n"
    "  cancel-in-progress: ${{ github.ref != 'refs/heads/main' }}\n"
)
TWO_GROUP = ("${{ github.workflow }}-${{ github.event_name == 'workflow_dispatch' && format('dispatch-{0}', github.run_id) "
             "|| (github.ref == 'refs/heads/main' && github.sha || 'ci') }}")
TWO_CONC = (
    f"  group: {TWO_GROUP}\n"
    "  cancel-in-progress: false\n"
)
TWO = TWO.replace("TWO_CONC_HERE", TWO_CONC)


def wf(name: str) -> str:
    body = TWO.replace("NAME", name)
    if f"{name}.yml" in cl.PER_REF:
        body = body.replace(TWO_CONC, PER_REF_CONC)
    return body


# every tree is removed when the module's tests end, so a run leaves no directory behind
_TREES: list[Path] = []


def tearDownModule() -> None:
    for d in _TREES:
        shutil.rmtree(d, ignore_errors=True)


def tree(paths: str | None = GATE, **over: str | None) -> Path:
    d = Path(tempfile.mkdtemp())
    _TREES.append(d)
    w = d / ".github" / "workflows"
    w.mkdir(parents=True)
    files: dict[str, str | None] = {
        "quality-deep.yml": QD,
        "unsafe-and-parallel.yml": wf("unsafe-and-parallel"),
        "bench-gate.yml": wf("bench-gate"),
        "integration-status.yml": wf("integration-status"),
    }
    files.update(over)
    for k, v in files.items():
        if v is not None:
            (w / k).write_text(v, encoding="utf-8")
    if paths is not None:
        (d / ".github" / "paths").mkdir()
        (d / ".github" / "paths" / "unsafe-and-parallel.txt").write_text(paths, encoding="utf-8")
    return d


class Load(unittest.TestCase):
    def errors(self, paths: str | None = GATE, **over):
        return cl.check(tree(paths, **over))[0]

    def has(self, errors, text):
        self.assertTrue(any(text in e for e in errors), errors)

    def test_the_intended_shape_passes(self):
        self.assertEqual(self.errors(), [])

    def test_main_only_two_class_workflows_pass(self):
        main_only = wf("bench-gate").replace("[main, 'ci/**']", "[main]")
        self.assertEqual(self.errors(**{"bench-gate.yml": main_only}), [])

    # --- quality-deep -------------------------------------------------------------------

    def test_quality_deep_on_ci_fails(self):
        e = self.errors(**{"quality-deep.yml": QD.replace("  workflow_dispatch:\n", "  workflow_dispatch:\n  push:\n    branches: [main, 'ci/**']\n")})
        self.has(e, "triggers on ci/**")
        self.has(e, "triggers on push")

    def test_a_push_trigger_on_quality_deep_fails(self):
        e = self.errors(**{"quality-deep.yml": QD.replace("  workflow_dispatch:\n", "  workflow_dispatch:\n  push:\n    branches: [main]\n")})
        self.has(e, "triggers on push")

    def test_a_per_ref_group_on_quality_deep_fails(self):
        e = self.errors(**{"quality-deep.yml": QD.replace("${{ github.workflow }}", "${{ github.workflow }}-${{ github.ref }}")})
        self.has(e, "per ref")

    def test_uncapped_or_wide_mutation_matrix_fails(self):
        self.has(self.errors(**{"quality-deep.yml": QD.replace("      max-parallel: 4\n", "")}), "no max-parallel")
        self.has(self.errors(**{"quality-deep.yml": QD.replace("max-parallel: 4", "max-parallel: 32")}), "exceeds")

    def test_the_dispatch_group_of_quality_deep_is_the_one_exact_form(self):
        own = ("${{ github.workflow }}${{ github.event_name == 'workflow_dispatch' && (inputs.diff_base != '' && "
               "'-diff' || inputs.only != '' && '-only') || '' }}")
        self.assertEqual(self.errors(**{"quality-deep.yml": QD.replace("${{ github.workflow }}", own)}), [])
        for other in ("${{ github.workflow }}-${{ github.event_name }}", "${{ github.workflow }}${{ inputs.diff_base }}",
                      own.replace("'-diff'", "inputs.diff_base"), own.replace("'-only'", "inputs.only"),
                      own.replace(" || inputs.only != '' && '-only'", ""), "${{ github.run_id }}"):
            with self.subTest(group=other):
                self.has(self.errors(**{"quality-deep.yml": QD.replace("${{ github.workflow }}", other)}),
                         "not the workflow's one group")
        self.has(self.errors(**{"quality-deep.yml": QD.replace("${{ github.workflow }}", own.replace("'-diff'", "github.ref"))}),
                 "per ref")

    def test_a_cancelling_group_on_quality_deep_fails(self):
        self.has(self.errors(**{"quality-deep.yml": QD.replace("cancel-in-progress: false", "cancel-in-progress: true")}),
                 "never cut off")
        self.has(self.errors(**{"quality-deep.yml": QD.replace("  cancel-in-progress: false\n", "")}), "never cut off")

    def test_the_weekly_run_may_have_two_more_jobs_at_a_time_and_no_other_form_is_read(self):
        def pair(weekly, other):
            return QD.replace("max-parallel: 4", "max-parallel: ${{ needs.mutants-plan.outputs.mode == 'weekly' && "
                              f"{weekly} || {other} }}}}")
        self.assertEqual(self.errors(**{"quality-deep.yml": pair(cl.WEEKLY_MAX_PARALLEL, cl.MAX_PARALLEL)}), [])
        self.has(self.errors(**{"quality-deep.yml": pair(cl.WEEKLY_MAX_PARALLEL + 1, cl.MAX_PARALLEL)}), "of the weekly run exceeds")
        self.has(self.errors(**{"quality-deep.yml": pair(cl.WEEKLY_MAX_PARALLEL, cl.MAX_PARALLEL + 1)}), "exceeds")
        self.has(self.errors(**{"quality-deep.yml": QD.replace("max-parallel: 4", "max-parallel: ${{ fromJSON(vars.N) }}")}),
                 "not read")
        self.has(self.errors(**{"quality-deep.yml": QD.replace("      max-parallel: 4\n", "      max-parallel: 4\n      # x\n"
                                                               "    other:\n      max-parallel: ${{ inputs.n }}\n")}), "not read")

    # --- the two-class concurrency --------------------------------------------------------

    def test_a_per_ref_group_fails(self):
        for name in cl.TWO_CLASS:
            body = wf(name.rsplit(".", 1)[0]).replace(cl.TWO_CLASS_GROUP, "${{ github.workflow }}-${{ github.ref }}")
            self.has(self.errors(**{name: body}), "not the two-class group")

    def test_a_single_workflow_group_fails(self):
        body = wf("bench-gate").replace(cl.TWO_CLASS_GROUP, "${{ github.workflow }}")
        self.has(self.errors(**{"bench-gate.yml": body}), "not the two-class group")

    def test_one_group_for_every_main_commit_or_a_group_a_manual_run_shares_fails(self):
        # the shape before 2026-11-25: a third main push replaced the waiting run of the second, and a manual
        # run waited in the class of its ref
        self.assertEqual(cl.TWO_CLASS_GROUP, TWO_GROUP)
        old = "${{ github.workflow }}-${{ github.ref == 'refs/heads/main' && 'main' || 'ci' }}"
        no_dispatch = "${{ github.workflow }}-${{ github.ref == 'refs/heads/main' && github.sha || 'ci' }}"
        for name in cl.TWO_CLASS:
            for shape in (old, no_dispatch):
                body = wf(name.rsplit(".", 1)[0]).replace(TWO_GROUP, shape)
                self.assertNotEqual(body, wf(name.rsplit(".", 1)[0]))
                self.has(self.errors(**{name: body}), "not the two-class group")
            real = (Path(__file__).resolve().parent.parent / ".github" / "workflows" / name).read_text(encoding="utf-8")
            self.assertEqual(real.count(f"  group: {TWO_GROUP}\n  cancel-in-progress: false\n"), 1, name)

    def test_a_missing_group_fails(self):
        for name in cl.TWO_CLASS:
            body = wf(name.rsplit(".", 1)[0]).replace(f"  group: {cl.TWO_CLASS_GROUP}\n", "")
            self.has(self.errors(**{name: body}), "no top-level concurrency group")

    def test_a_missing_concurrency_block_fails(self):
        body = wf("integration-status")
        body = body.split("concurrency:")[0] + "jobs:" + body.split("\njobs:", 1)[1]
        e = self.errors(**{"integration-status.yml": body})
        self.has(e, "no top-level concurrency group")
        self.has(e, "cancel-in-progress is None")

    def test_cancel_in_progress_true_fails(self):
        for name in cl.TWO_CLASS:
            body = wf(name.rsplit(".", 1)[0]).replace("cancel-in-progress: false", "cancel-in-progress: true")
            self.has(self.errors(**{name: body}), "cancel-in-progress is 'true'")

    def test_cancel_in_progress_on_branches_only_fails(self):
        body = wf("bench-gate").replace("cancel-in-progress: false", "cancel-in-progress: ${{ github.ref != 'refs/heads/main' }}")
        self.has(self.errors(**{"bench-gate.yml": body}), "cancel-in-progress is")

    # --- the per-ref concurrency of unsafe-and-parallel -----------------------------------

    def test_the_fixture_uses_the_per_ref_shape(self):
        # the shape the checks below mutate (a vacuous fixture would pass them all)
        body = wf("unsafe-and-parallel")
        self.assertIn(PER_REF_CONC, body)
        self.assertNotIn(TWO_CONC, body)

    def test_the_two_class_group_on_miri_fails(self):
        # one ci/** slot for every branch: a newer branch's run replaced another branch's waiting run
        body = wf("unsafe-and-parallel").replace(PER_REF_CONC, TWO_CONC)
        self.has(self.errors(**{"unsafe-and-parallel.yml": body}), "not the per-ref group")

    def test_a_single_group_on_miri_fails(self):
        body = wf("unsafe-and-parallel").replace(PER_REF_GROUP, "${{ github.workflow }}")
        self.has(self.errors(**{"unsafe-and-parallel.yml": body}), "not the per-ref group")

    def test_a_group_a_manual_run_shares_with_the_push_run_of_its_ref_fails(self):
        # the shapes before 2026-11-25: a dispatch of a ci/** ref cancelled that ref's push run, or was cancelled by it
        self.assertEqual(cl.PER_REF_GROUP, PER_REF_GROUP)
        for shared in ("${{ github.workflow }}-${{ github.ref }}",
                       "${{ github.workflow }}-${{ github.ref == 'refs/heads/main' && github.sha || github.ref }}"):
            body = wf("unsafe-and-parallel").replace(PER_REF_GROUP, shared)
            self.assertNotEqual(body, wf("unsafe-and-parallel"))
            self.has(self.errors(**{"unsafe-and-parallel.yml": body}), "not the per-ref group")

    def test_the_workflow_of_this_repository_has_the_group_the_rule_names(self):
        real = (Path(__file__).resolve().parent.parent / ".github" / "workflows" / "unsafe-and-parallel.yml").read_text(encoding="utf-8")
        self.assertEqual(real.count(f"  group: {PER_REF_GROUP}\n"), 1)

    def test_miri_cancel_false_fails(self):
        # an older run of the same branch would keep a runner after a newer push superseded it
        body = wf("unsafe-and-parallel").replace("${{ github.ref != 'refs/heads/main' }}", "false")
        self.has(self.errors(**{"unsafe-and-parallel.yml": body}), "cancel-in-progress is 'false'")

    def test_miri_cancel_true_fails(self):
        # a newer main push would cut off the main run that a landing reads
        body = wf("unsafe-and-parallel").replace("${{ github.ref != 'refs/heads/main' }}", "true")
        self.has(self.errors(**{"unsafe-and-parallel.yml": body}), "cancel-in-progress is 'true'")

    def test_miri_per_ref_without_the_path_gate_fails(self):
        # a group per ref is bounded only by the path gate: without it every ci/** push starts a copy
        body = wf("unsafe-and-parallel").replace(" --patterns-file .github/paths/unsafe-and-parallel.txt", "")
        self.has(self.errors(**{"unsafe-and-parallel.yml": body}), "without its path gate")

    # --- the path gate of unsafe-and-parallel ---------------------------------------------

    def test_unsafe_on_ci_without_the_patterns_file_fails(self):
        body = wf("unsafe-and-parallel").replace(" --patterns-file .github/paths/unsafe-and-parallel.txt", "")
        self.has(self.errors(**{"unsafe-and-parallel.yml": body}), "without its path gate")

    def test_unsafe_gate_file_missing_fails(self):
        self.has(self.errors(paths=None), "is missing")

    def test_unsafe_gate_matching_all_src_fails(self):
        for broad in ("src/**", "**/*.rs", "src/*.rs", "**"):
            self.has(self.errors(paths=GATE + broad + "\n"), "selects src/")

    def test_unsafe_gate_with_a_bad_pattern_fails(self):
        self.has(self.errors(paths="src/{a,b}.rs\n"), "unsupported character")

    def test_unsafe_job_not_waiting_for_the_gate_fails(self):
        body = wf("unsafe-and-parallel").replace("  other:\n    needs: changes\n    if: needs.changes.outputs.run == 'true'\n", "  other:\n")
        self.has(self.errors(**{"unsafe-and-parallel.yml": body}), "job other does not wait")

    def test_unsafe_without_a_changes_job_fails(self):
        body = wf("unsafe-and-parallel").replace("  changes:\n", "  decide:\n")
        self.has(self.errors(**{"unsafe-and-parallel.yml": body}), "without a `changes` job")

    def test_unsafe_with_no_heavy_job_fails(self):
        body = wf("unsafe-and-parallel").split("  heavy:\n")[0]
        self.has(self.errors(**{"unsafe-and-parallel.yml": body}), "compared nothing")

    def test_unsafe_main_only_needs_no_gate(self):
        body = wf("unsafe-and-parallel").replace("[main, 'ci/**']", "[main]").replace(" --patterns-file .github/paths/unsafe-and-parallel.txt", "")
        self.assertEqual(self.errors(paths=None, **{"unsafe-and-parallel.yml": body}), [])

    def test_bench_gate_on_ci_needs_no_narrow_gate(self):
        body = wf("bench-gate").replace(" --patterns-file .github/paths/NAME.txt", "")
        self.assertEqual(self.errors(**{"bench-gate.yml": body}), [])

    # --- coverage of the check itself -----------------------------------------------------

    def test_a_missing_workflow_is_reported(self):
        self.has(self.errors(**{"bench-gate.yml": None}), "missing")

    def test_no_workflow_compares_nothing_and_fails(self):
        errors, seen = cl.check(tree(**{k: None for k in cl.HEAVY}))
        self.assertEqual(seen, 0)
        self.has(errors, "compared nothing")

    def test_ci_in_a_job_body_is_not_mistaken_for_a_trigger(self):
        body = QD.replace("      max-parallel: 4\n", "      max-parallel: 4\n    steps:\n      - run: echo ci/**\n")
        self.assertEqual(self.errors(**{"quality-deep.yml": body}), [])

    def test_the_repository_passes(self):
        errors, seen = cl.check(HERE.parent)
        self.assertEqual(errors, [])
        self.assertEqual(seen, len(cl.HEAVY))


if __name__ == "__main__":
    unittest.main()
