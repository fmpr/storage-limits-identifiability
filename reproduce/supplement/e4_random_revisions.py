"""Recompute the random-revision intervals and shifts in Supplement E.4.

Usage: python reproduce/supplement/e4_random_revisions.py
Reads the sample plan and estimator runs in revisions/part1 and profiled
information eigenvalues in estimator/grid.
"""

import numpy as np
from scipy.stats import beta

from common import document, finish, grid_fits, of, records, rnd, show, span, window_key
from rev_report import outcome


def interval(k, n):
    lo = beta.ppf(0.025, k, n - k + 1) if k else 0
    hi = beta.ppf(0.975, k + 1, n - k) if k < n else 1
    return f"{rnd(100 * lo, 0)}--{rnd(100 * hi, 0)}"


def main():
    plan = document("revisions", "part1", "plan.json")
    runs = {(r["kind"], window_key(r), r["shape"], r["eps"], r["s"]): r
            for r in records("revisions", "part1", "c.jsonl")}
    eig = {window_key(r): np.asarray(r["F_eig"]) for r in grid_fits()
           if r["s"] == 0.01 and "F_eig" in r}
    noise = 0.01
    for shape, printed_ci, printed_shift in (("level", "14--40", "0.69"), ("white", "6--28", "0.54")):
        shifts, crossings = [], []
        newly_silent = 0
        for fields in plan["sample"]:
            key = tuple(fields)
            baseline = runs["arm0", key, None, 0.0, noise]
            revised = runs["random", key, shape, 0.01, noise]
            old, a = outcome(baseline, noise, baseline["cap_med"], baseline["nu_f"])
            new, b = outcome(revised, noise, revised["cap_med"], revised["nu_f"])
            if new == "silent" and old == "clean":
                newly_silent += 1
                if not a["material"]:
                    crossings.append((a["err"], b["err"] - a["err"]))

            scale = noise * revised["cap_med"] / revised["ref_med"]
            estimates = []
            for row in (baseline, revised):
                e = np.asarray(row["est"]["z_dir"]) / np.sqrt(eig[key]) * scale
                assert abs(np.linalg.norm(e) - row["est"]["err_id_rel"]) < 1e-10, key
                estimates.append(e)
            shifts.append(np.linalg.norm(estimates[1] - estimates[0]))

        show(f"{shape} revisions, 95% Clopper–Pearson interval (%)", interval(newly_silent, len(plan["sample"])), printed_ci)
        show(f"{shape} revisions, median identified-plan shift (%)", rnd(100 * np.median(shifts)), printed_shift)
        if shape == "level":
            show("newly silent level cases crossing the materiality threshold",
                 of(len(crossings), newly_silent), "10 of 12")
            show("unrevised errors in threshold-crossing cases (%)", span([100 * err for err, _ in crossings]), "0.58--0.97")
            change = [100 * delta for _, delta in crossings]
            show("threshold-crossing error increases (percentage points)",
                 f"{rnd(min(change))}--{rnd(max(change), 1)}", "0.15--1.0")
    finish()


if __name__ == "__main__":
    main()
