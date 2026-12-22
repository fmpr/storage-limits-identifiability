"""Recompute the better-point power, witness starts and QP checks in Supplement D.

Usage: python reproduce/supplement/d_better_point.py
Reads estimator/grid fits and the search and witness-start records in
estimator/better-point, and the development re-runs of the executor-witness window in
estimator/better-point/witness-runs (runs 1-4; run 5 is seed4.jsonl). Rebuilds the two conditioning windows.
"""

import numpy as np

from common import finish, fit_key, grid_fits, of, records, rnd, show, span
from est_fit import Window
from est_grade import HP, MU, arm_priors, episode, setup_window
from est_miqp import CHECK, verdict_of_record


def power():
    fits = {fit_key(row): row["arms"]["truth_free"] for row in grid_fits() if "arms" in row}
    search = {}
    for filename in ("bps.jsonl", "seed4.jsonl"):
        search.update((fit_key(row), row) for row in records("estimator", "better-point", filename))
    searched = [row for row in search.values() if not row.get("skipped")]

    known = []
    for row in searched:
        fit = fits.get(fit_key(row), {})
        losses = [fit[k] for k in ("L_true", "L_oracle") if fit.get(k) is not None]
        if losses and min(losses) < row["L_loc"] - row["tol"]:
            known.append((row, 1 - min(losses) / row["L_loc"]))
    return searched, known, fits


def found_count(known):
    return sum(verdict_of_record(row) in ("better_point", "executor_witness") for row, _ in known)


def witness_runs():
    # The five 300 s runs of the executor-witness window: four development re-runs and the final seed4.jsonl.
    key = ("k0.003/12-6", 4, "step", 8, 0.1)
    runs = []
    for parts in [("witness-runs", f"run{i}.jsonl") for i in range(1, 5)] + [("seed4.jsonl",)]:
        rows = [r for r in records("estimator", "better-point", *parts) if fit_key(r) == key]
        assert len(rows) == 1, parts
        runs.append(rows[0])
    found = [r for r in runs if verdict_of_record(r) == "executor_witness"]
    empty = [r for r in runs if verdict_of_record(r) == "none_found"]
    assert len(found) + len(empty) == len(runs)
    # time of the first incumbent whose executor loss is below the local loss by more than the tolerance
    times = [min(i["t"] for i in r["incumbents"] if i["t"] is not None and i["L_exec"] < r["L_loc"] - r["tol"])
             for r in found]
    show("witness-window runs finding the point", of(len(found), len(runs)), "4 of 5")
    show("time the point was found (s)", span(times, lambda x: rnd(x, 0)), "270--300")
    show("nodes in the run finding nothing", ", ".join(f"{int(r['nodes']):,}" for r in empty), "14,981")
    show("nodes in the other runs", span([int(r["nodes"]) for r in found], lambda n: f"{n:,}"), "17,289--20,473")


def conditioning():
    # Compare the executor and the reference solution at two calls in each window.
    checks = [
        ("k0.0/12-4", 2, "constant", 0, 0.0),
        ("k0.003/12-6", 4, "step", 8, 0.1),
    ]
    smallest = []
    lower_objective = 0
    for cell, seed, family, t, s in checks:
        inst, cfg, sched, ep, xs, noise = episode(seed, family, cell)
        w = setup_window(inst, cfg, sched, ep, xs, t)
        sigma = s * np.median(inst.capacity)
        observed = [ep.actions[t + j] + sigma * noise[t + j] for j in range(HP)]
        truth = w["theta_true"]
        priors = arm_priors(seed, family, t, HP, w["cols"], int(inst.n_regions), truth, w["persistence"])
        win = Window(w["steps"], w["Es"], observed, priors["truth_free"][0], MU)
        ev = win.evaluate(truth)
        differences = []
        for j in (0, 5):
            step = win.steps[j].qp
            target = win.Es[j] @ truth
            ref, _, _ = step.solve(target)
            action = ev.handles[j].a.ravel()
            linear = step.c(target)
            exec_value = 0.5 * action @ step.Q @ action + linear @ action
            ref_value = 0.5 * ref @ step.Q @ ref + linear @ ref
            smallest.append(np.linalg.eigvalsh(step.Q).min())
            differences.append(exec_value - ref_value)
        lower_objective += all(diff < 0 for diff in differences)
    show("smallest inner Hessian eigenvalue", rnd(min(smallest)), "0.02")
    show("conditioning windows with lower executor objective", of(lower_objective, len(checks)), "2 of 2")


def main():
    searched, known, fits = power()
    show("pairs with a known better point", of(len(known), len(searched)), "16 of 48")
    improvements = [100 * value for _, value in known]
    show("known relative loss improvement (%)",
         f"{rnd(min(improvements), 1)}--{rnd(max(improvements), 0)}", "0.8--100")
    show("known-point searches finding an improvement", found_count(known), 0)
    # Node counts refer to the searches that reached branch and bound.
    nodes = [r["nodes"] for r, _ in known if r["nodes"] > 0]
    rounded_nodes = [int(float(f"{n:.2g}")) for n in nodes]
    show("branch-and-bound node range", span(rounded_nodes, lambda n: f"{n:,}"), "9,700--87,000")
    show("failed re-checks in the known-point cohort",
         of(sum(verdict_of_record(r) == "failed_recheck" for r, _ in known), len(known)), "2 of 16")

    true_better = {fit_key(r) for r, _ in known if fits[fit_key(r)]["L_true"] < r["L_loc"] - r["tol"]}
    saved = list(records("estimator", "better-point", "witness_start.jsonl"))
    trials = [r for r in saved if r["kind"] == "witness"]
    assert {fit_key(r) for r in trials} == true_better, "witness-start records differ from the true-plan cohort"
    show("true plans beating the local loss", of(len(true_better), len(known)), "13 of 16")
    show("reference starts passing the programme check", of(sum(r["ref_check"]["ok"] for r in trials), len(trials)), "1 of 13")
    show("starts accepted", sum(r["start"] == "accepted" for r in trials), 3)
    show("runs with no incumbent", sum(r["sol_count"] == 0 for r in trials), 10)
    incumbents = [r["recheck"] for r in trials if r["sol_count"] > 0]
    rejected = [r for r in incumbents if not r["ok"]]
    show("rejected incumbents", of(len(rejected), len(incumbents)), "2 of 3")
    primal = [r["cert"]["primal"] for r in rejected]
    show("primal violations on rejection", f"{span([x * 1e8 for x in primal], lambda x: rnd(x, 0))} × 1e-8",
         "2--4 × 1e-8")
    assert all(r["cert"]["primal"] > CHECK["primal"] for r in rejected)
    show("maximum executor-to-reference action difference",
         f"{max(r['d_actions_exec_vs_ref'] for r in saved):.0e}", "1e-04")
    witness_runs()
    conditioning()
    finish()


if __name__ == "__main__":
    main()
