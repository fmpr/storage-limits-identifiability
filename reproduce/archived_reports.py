"""Regenerate the reports of the start-strategy, plan-revision and alias studies from the archived records.

Usage:  python reproduce/archived_reports.py start-strategies > start-strategies.md
        python reproduce/archived_reports.py revisions > revisions.md
        python reproduce/archived_reports.py alias-test > alias-test.md
        (reads results/start-div-full, results/start-div-econtrols, results/revisions/part1, results/alias-test and
        results/estimator/grid, or $RHPLAN_RESULTS; the alias test writes result.md and result.json into each case
        folder and report.md into results/alias-test/arm-c and results/alias-test/line-check; it exits with status 1
        because cases 1 and 6 have failed profile solves, which the supplement reports as "numerically unresolved")

Each record carries the build ID of the code that wrote it, a hash of its source files, and the report scripts
refuse records of another build. This release renames and recomments that code and adds options used by later
studies (connected regions, outlet reserve) whose defaults leave the earlier runs unchanged, so its own build IDs
differ. Re-runs of stored episodes and estimator windows with this code reproduce the records exactly
(reproduce/rerun_sample.py, reproduce/rerun_estimator.py).

This script sets the archived build IDs below and then runs the report scripts unchanged. Their other checks stay in
force: one build per record file, the frozen plans' content hashes, and the plans re-derived from the estimator grid.

The alias test also hashes its inputs (case, builds, noise scale, prior, logged actions, loaded sources and plan), and
that hash includes the absolute paths of the records it was given, so it cannot match on another machine. Before
release, each case was rebuilt from the archived records and its hash recomputed with the original absolute paths: it
equalled the stored inputs ID for all eight cases. The same hash with paths relative to the results root is stored
below (ALIAS_INPUT_DIGESTS). Here each case is rebuilt, compared field by field with its case.json, and its
path-independent hash compared with the stored one; only if both agree is the stored inputs ID accepted.
"""
from __future__ import annotations

import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "experiments"))
sys.path.insert(0, os.path.dirname(HERE))

ESTIMATOR_BUILD = "3a3df49bd9f9891b"     # estimator grid, results/estimator/grid
START_BUILD = "42ec9504f53062d0"         # start strategies, results/start-div-full and results/start-div-econtrols
REVISION_BUILD = "d7e80d5f46e4bc3c"      # plan revisions, results/revisions/part1
EXTRA_CONTROLS_BUILD = "2d77baa1c2c06f4d"  # extra controls of the start strategies, results/start-div-econtrols
ALIAS_BUILD = "84637a6fbee842bb"         # alias-test diagnostics, results/alias-test
MODES = ("start-strategies", "revisions", "alias-test")


# Path-independent input hashes of the eight alias cases (see the module docstring).
ALIAS_INPUT_DIGESTS = {
    "case1": "24c343aacb3e7662", "case2": "492c78af2e75cbef", "case3": "86627dd93b499cf5", "case4": "20bd35fc084bcc62",
    "case5": "5f1bd902887976a9", "case6": "ccaed4b30ac31c7c", "case7": "eaa2c0bc31a5b06c", "case8": "dd26d2146276c462",
}


def relative_sources(root):
    """Map absolute paths under the results root to "results/..." paths, inside nested dicts and lists."""
    def rel(x):
        if isinstance(x, dict):
            return {k: rel(v) for k, v in x.items()}
        if isinstance(x, list):
            return [rel(v) for v in x]
        return "results/" + x[len(root):] if isinstance(x, str) and x.startswith(root) else x
    return rel


def inputs_digest(AT, case, source_map):
    """The alias test's input hash of a case, with every source passed through source_map."""
    given, saved = case.given, case.__dict__.pop("_inputs", None)
    case.given = {k: dict(v, source=source_map(v["source"])) for k, v in given.items()}
    try:
        return AT.inputs_id(case)
    finally:
        case.__dict__.pop("_inputs", None)
        case.given = given
        if saved is not None:
            case.__dict__["_inputs"] = saved


def checked_alias_cases(AT, out, digests=ALIAS_INPUT_DIGESTS):
    """Replace alias_test.build_case by a version that checks the rebuilt case against its stored case.json and the
    stored path-independent input hash."""
    rel = relative_sources(AT.results(""))
    build = AT.build_case

    def build_case(spec):
        case = build(spec)
        stored = json.load(open(os.path.join(out, case.name, "case.json")))
        rebuilt = json.loads(json.dumps(dict(
            name=case.name, key=list(case.key), build=case.build, diag_build=AT.DIAG_BUILD, plan=case.plan,
            given={k: dict(theta=[float(x) for x in v["theta"]], source=rel(v["source"])) for k, v in case.given.items()},
            theta_true=[float(x) for x in case.theta_true]), default=str))
        diff = sorted(k for k in rebuilt if rebuilt[k] != stored.get(k))
        if diff:
            sys.exit(f"{case.name}: rebuilt inputs differ from case.json in {diff}")
        if digests is not None:
            got = inputs_digest(AT, case, rel)
            if got != digests.get(case.name):
                sys.exit(f"{case.name}: input hash {got} differs from the archived {digests.get(case.name)}")
        case.__dict__["_inputs"] = stored["inputs"]
        return case

    AT.build_case = build_case


def alias_modules():
    """Import the alias-test modules with the archived build IDs set; returns them and the records folder."""
    import est_grade as G
    G.FINGERPRINT = ESTIMATOR_BUILD
    import rev_fork as F
    F.rev_fingerprint = lambda: REVISION_BUILD
    import start_div as S
    S.FINGERPRINT = START_BUILD
    import start_div_econtrols as EC
    EC.EC_BUILD = EXTRA_CONTROLS_BUILD
    import alias_test as AT
    AT.DIAG_BUILD = ALIAS_BUILD
    return AT, G.results("alias-test")


def main():
    if len(sys.argv) != 2 or sys.argv[1] not in MODES:
        sys.exit(__doc__)
    import est_grade as G
    G.FINGERPRINT = ESTIMATOR_BUILD
    import rev_fork as F
    F.rev_fingerprint = lambda: REVISION_BUILD
    if sys.argv[1] == "start-strategies":
        import start_div as S
        S.FINGERPRINT = START_BUILD
        import start_div_report as report
        out = G.results("start-div-full")
    elif sys.argv[1] == "alias-test":
        AT, out = alias_modules()
        import alias_restarts
        import alias_line_check
        checked_alias_cases(AT, out)
        sys.argv = [sys.argv[0], "assemble", "--out", out]
        status = 0
        try:
            AT.main()
        except SystemExit as e:   # exits 1 when a case has validity problems: cases 1 and 6, failed profile solves
            status = e.code
        alias_restarts.report(os.path.join(out, "arm-c"))
        alias_line_check.report(os.path.join(out, "line-check"))
        sys.exit(status)
    else:
        import rev_est, rev_matched  # noqa: F401  (their module-level build IDs now take the archived value)
        import rev_report as report
        out = G.results("revisions", "part1")
    sys.argv = [sys.argv[0], "--out", out]
    report.main()


if __name__ == "__main__":
    main()
