# Storage limits and the local identifiability of regional plans in receding-horizon control

Code for the paper of the same title ([arXiv:2612.34825](https://arxiv.org/abs/2612.34825), submitted to *Automatica*). It simulates a receding-horizon controller that
steers storage levels on a flow network towards regional targets, logs its actions, and computes, in exact
arithmetic, how much of the regional plan a window of logged actions identifies. It also contains the estimator of
Section 5, the plan-revision study of Section 6, and the checks reported in the supplement.

## Contents

| Path | What it is |
|---|---|
| `rhplan/` | Networks and regions, plan schedules, the executor (one receding-horizon QP per day), closed-loop rollouts |
| `experiments/` | Episodes and window identification (`episodes.py`, `exact.py`, `core.py`), exact strengths, limit-removal re-solves, connected regions, outlet reserve, estimator, start strategies, alias test, plan revisions, worked case |
| `scripts/` | One launcher per study, with the settings used for the paper |
| `reproduce/` | `paper_numbers.py` recomputes Tables 2-4, the data of Figure 2 and selected Section 4 numbers from the records; `rerun_sample.py` re-runs stored episodes and compares them field by field |
| `data/worked-case/` | Exact maps and corrected reference values of the worked case (Supplement A.5 says which were computed before the final runs) |
| `tests/` | Unit tests of `rhplan` |

## Installation

Python 3.12 with numpy, scipy, python-flint, clarabel and cvxpy (versions used for the paper: numpy 2.5.3,
scipy 1.18.1, python-flint 0.9.0, clarabel 0.11.1, cvxpy 1.9.3). The mixed-integer search of Supplement D also needs
Gurobi (gurobipy 13 and a licence) to run the search and its fixtures (8-12 in `experiments/est_fixtures.py`); reading
its records, the unit tests and every other script and check run without it.

    python -m venv .venv && . .venv/bin/activate
    pip install numpy scipy python-flint clarabel cvxpy pytest
    python -m pytest -q          # 204 tests, about a minute

All runs used one BLAS thread per process (`OPENBLAS_NUM_THREADS=1`); the launchers set it.

## Reproducing the paper's numbers from the records

The experiment records (724 MB in 1,485 files) are archived on Zenodo, https://doi.org/10.5281/zenodo.25525748
(`records.tar.gz`, CC BY 4.0). `tar xzf records.tar.gz` at the repository root creates `results/`; to keep them
elsewhere, move that folder to a writable location and name it in `RHPLAN_RESULTS`. Every script reads its default
paths under that root, and several report scripts write their reports next to the records they read. The commands
below name the root `$R`:

    export RHPLAN_RESULTS=/path/to/records    # or leave it unset and unpack into results/
    R=$(realpath "${RHPLAN_RESULTS:-results}")    # absolute: some launchers run from experiments/
    python experiments/connected_report.py --grid $R/connected --seed-list 100-115
    python experiments/outlets_report.py --grid $R/outlets --base $R/connected
    python experiments/outlets_strength.py --grid $R/outlets --base $R/connected
    python experiments/worked_case.py --report $R/worked-case/report.md
    python reproduce/paper_numbers.py

The three report scripts write their markdown and JSON reports into `$R/connected` and `$R/outlets`.
`paper_numbers.py` reads the JSON reports, prints each value of Tables 2-4 and the Section 4 numbers it covers next to
the value printed in the paper, compares the Figure 2 data with the stored figure data as a whole, and ends with the
number of mismatches (0 for the archived records). The worked case (Section 3.5, Table 1) runs in a
few seconds and checks its results against the two prediction files in `data/worked-case/`.

The other studies have their own report scripts, which read the records and print the tables of the supplement:
`sweep_strength_report.py` and `sweep_report.py` (sweep), and `est_report.py`, `est_reanalysis.py` and `est_tails.py`
(estimator). The mixed-integer search of Supplement D:

    python experiments/est_miqp.py --report $R/estimator/better-point/bps.jsonl \
        $R/estimator/better-point/seed4.jsonl --manifest $R/estimator/better-point/bps-strata.json \
        --report-out better-point.md

`seed4.jsonl` is the re-run of one window (the executor witness) and replaces its row in `bps.jsonl`; the four
development re-runs of that window are in `witness-runs/`. The archived search used an earlier stopping rule, which
could end a search on an incumbent's objective before checking it; this release stops early only on a checked better
point. Row 22 of `bps.jsonl` (12 nodes, six regions, constant plan, seed 5, day 16, noise 10%) was ended by that rule
after 0.12 s, so that window was in effect not searched (Supplement D). Row 45 (the executor-witness window) also
ended before its time limit, at 288 s; the reports use its re-run in `seed4.jsonl` instead.

The start strategies (Supplement E.2), the alias test (E.3) and the plan revisions (Section 6, E.4) check that their
records come from the same build as the code reading them. This release has other build IDs than the code that wrote
the records (see the next section), so these reports run through a script that sets the archived IDs and keeps every
other check:

    python reproduce/archived_reports.py start-strategies > start-strategies.md
    python reproduce/archived_reports.py alias-test > alias-test.md
    python reproduce/archived_reports.py revisions > revisions.md

The alias-test report writes `result.md` and `result.json` into each case folder of `$R/alias-test` and `report.md`
into its `arm-c` and `line-check` folders, so the records must be writable. It exits with status 1 after writing all
three parts: cases 1 and 6 have failed profile solves, which Supplement E.3 reports as numerically unresolved.

Selected result numbers of the supplement (Sections D, E and G) and the single-target errors of Section 6 are
recomputed by the scripts in `reproduce/supplement/`, one per section, which print each value next to the printed one
and exit with status 1 on any mismatch; `reproduce/supplement/README.md` lists which number each script checks (`g1_nested.py` reads the nested-target records
in `$R/sweep-nested`).
Supplement A.4 and A.6 are exact examples (`reproduce/supplement/a4_example.py`, `reproduce/remark1_example.py`), and
Supplement F's count of solver retries is `reproduce/fallback_count.py`. The other numbers of Supplement A are
derivations shown in the text (A.3, A.6), cross-checks of the exact arithmetic (A.2) or the record of what was
predicted before the worked case was run (A.5).
Not every printed number has a script: besides those derivations and cross-checks, some counts and ranges were
assembled by hand from the reports or the records, for example the network-total counts of Section 4.4, the window
totals of Supplement A.1 and the sampled calls of Supplement C.

## Re-running the experiments

Each launcher in `scripts/` runs one study with the paper's settings and writes under the results root:

| Launcher | Study | Wall time of the paper's runs (processes) |
|---|---|---|
| `run_sweep.sh` | Section 4 sweep: episodes, exact strengths, limit-removal re-solves | about 10 h (14) for episodes and re-solves |
| `run_connected.sh <stage>` | Connected regions (stages id, controls, strengths, attribution) | 37 min (28) for id and controls |
| `run_outlets.sh <stage>` | Outlet reserve (stages id, controls, strengths, attribution, contact); baseline controls go to `outlets-base-controls` | 1.5 h (20) |
| `run_estimator.sh` | Section 5 estimator grid | 63 h (12) |
| `run_start_strategies.sh full` | Supplement E.1-E.2 | 1.6 h (32) |
| `run_alias_test.sh <case>` | Supplement E.3, one case per call | |
| `run_revisions.sh` | Section 6 plan revisions | 7 h (12) |
| `run_better_point.sh` | Supplement D (Gurobi) | 1.4 h (3) |

The simulations are deterministic given the network seed, plan type and regime. The timed mixed-integer search of
Supplement D is not. `reproduce/rerun_sample.py` re-runs a random
sample of stored episodes with this code and compares every recorded field except timings:

    python reproduce/rerun_sample.py results/sweep/k0.0/12-4 results/outlets/connected/k0.0/12-6 --per-cell 2

The records were produced by earlier versions of this code, between October and November 2026. This release differs
from them in names, comments and file paths, in options added for the later studies (connected regions, outlet
reserve) whose defaults leave the earlier runs unchanged, and in fields it records in addition (these are listed, not
compared).
The run scripts record a build fingerprint. The episode stages refuse to extend records of another build, while some
later stages check only their inputs or the outputs already present, so a partial re-run must start in a new output
directory.

Most later studies also refuse inputs written by another build (the estimator, which reads the sweep, does not), so
the archived records cannot feed a re-run with this code: a study is re-run together with the studies it reads, in a new, empty results root, in this order:

1. `run_sweep.sh`, then `run_estimator.sh` (reads the sweep).
2. From the estimator grid of step 1: `run_start_strategies.sh full 32 $R/start-div-full` and then its extra controls,
   `python experiments/start_div_econtrols.py --out $R/start-div-econtrols`; then `run_alias_test.sh <case>` for
   cases 1-8 (the alias test reads both folders at these paths).
3. Also from the estimator grid of step 1: `run_revisions.sh` and `run_better_point.sh`.
4. Independently of steps 1-3: `run_connected.sh` with each stage in turn (`id`, `controls`, `strengths`,
   `attribution`), then `run_outlets.sh` with `id`, `controls`, `strengths`, `attribution` and `contact` (it reads the
   connected regions).
5. Three further runs feed the supplement checks and the alias report: the nested-target episodes read by
   `reproduce/supplement/g1_nested.py` (`python experiments/episodes.py --nested-targets --nodes 12 --regions 4
   --configs H3b1 --modes tracking --seeds 8 --out $R/sweep-nested/12-4`, and the same with `--regions 6` into
   `12-6`, at the default costs kappa = 0 and rho = 0.01 of the sweep cells it is compared with, at any time), and, after step 2, the alias restarts
   and line check (`python experiments/alias_restarts.py run --out $R/alias-test/arm-c` and
   `python experiments/alias_line_check.py run --out $R/alias-test/line-check`).

The archived reports of the start strategies, alias test and revisions are reproduced from the records with
`reproduce/archived_reports.py`, without re-running.

## Citation

    F. Rodrigues. Storage limits and the local identifiability of regional plans in receding-horizon control.
    arXiv:2612.34825, 2026. Submitted to Automatica. https://arxiv.org/abs/2612.34825

## Licence

MIT (see `LICENSE`).
