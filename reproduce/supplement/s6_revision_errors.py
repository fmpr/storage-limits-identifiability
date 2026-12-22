"""Recompute single-target errors in Section 6 and Supplement E.5.

Usage: python reproduce/supplement/s6_revision_errors.py
Reads the adverse-revision plan and estimator runs in revisions/part1.
Rebuilds original targets and regional reference totals for qualifying windows.
"""

import math

import numpy as np
from scipy.stats import chi2

from common import document, finish, of, records, show, span, window_key
from est_grade import episode
from rev_fork import ref_vector


def main():
    plan = document("revisions", "part1", "plan.json")
    fits = list(records("revisions", "part1", "c.jsonl"))
    intended = {(*window_key(r), r["eps"]): r for r in plan["adverse"]}
    baseline = {window_key(r): r for r in fits if r["kind"] == "arm0" and r["s"] == 0}
    errors, exceeds = {}, {}
    for r in fits:
        if r["kind"] != "adverse" or r["s"] != 0 or r["eps"] > 0.01:
            continue
        key = window_key(r)
        assert intended[(*key, r["eps"])]["offsets_sha"] == r["offsets_sha"], key
        p0 = baseline[key]
        sigma = 0.01 * r["cap_med"]
        cutoff = chi2.ppf(0.99, r["n_obs"] - r["dim_theta"])
        if r["sse"] / sigma ** 2 > cutoff or r["est"]["err_id_rel"] <= 0.01 or p0["est"]["err_id_rel"] > 0.01:
            continue
        cell, seed, family, t = key
        inst, cfg, sched, *_ = episode(seed, family, cell)
        truth = sched.plan_at(t, cfg)
        theta = np.asarray(r["starts"][r["best"]]["theta"])
        delta = theta[:r["d_u"]].reshape(truth.shape) - truth
        assert math.isclose(np.linalg.norm(delta) / r["ref_med"], r["est"]["err_id_rel"], rel_tol=1e-10), key
        largest = float(np.max(np.abs(delta) / ref_vector(inst)[None, :]))
        assert key not in errors, key
        errors[key] = largest
        exceeds[key] = largest > r["departure"]
    show("largest single-target error across qualifying windows (%)", span([100 * x for x in errors.values()]), "1.07--1.63")
    show("windows with largest error greater than the revision", of(sum(exceeds.values()), len(errors)), "11 of 11")
    finish()


if __name__ == "__main__":
    main()
