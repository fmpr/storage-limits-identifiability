"""Recompute the tail-refit comparisons in Supplement E.1 and E.2.

Usage: python reproduce/supplement/e1_tail_refits.py
Reads the start-div-full fits and the estimator/grid fits.
Replays the worst estimate on the noise-free logs.
"""

import numpy as np

from common import finish, fit_key, grid_fits, of, rnd, show
from e2_start_strategies import study_rows
from est_fit import Window
from est_grade import HP, MU, arm_priors, episode, grade, setup_window
import start_div_report as report


def diagnostic_flags():
    """The estimator's feasible-witness gap flag per window and noise level, as stored with each grid fit."""
    return {fit_key(r): bool(r["arms"]["truth_free"]["gap_flag"]) for r in grid_fits() if "arms" in r}


def misfit_ratio(key):
    cell, seed, family, t, s = key
    fit = next(r for r in grid_fits() if fit_key(r) == key)["arms"]["truth_free"]
    theta = np.asarray(fit["starts"][fit["best"]]["theta"])
    inst, cfg, sched, ep, xs, _ = episode(seed, family, cell)
    w = setup_window(inst, cfg, sched, ep, xs, t)
    sigma = s * np.median(inst.capacity)
    ref = np.median(inst.Phi @ inst.s0)
    priors = arm_priors(seed, family, t, HP, w["cols"], int(inst.n_regions), w["theta_true"], w["persistence"])
    prior = priors["truth_free"][0]
    win = Window(w["steps"], w["Es"], ep.actions[t:t + HP], prior, MU)
    loss = win.evaluate(theta).L
    noise_free_sse = loss - MU * np.sum((np.maximum(theta, 0) - prior) ** 2)
    return sigma ** 2 * grade(w, theta, sigma, ref)["z2"] / noise_free_sse


def main():
    better = set()
    known = higher = 0
    grades, original = [], {}
    flags = diagnostic_flags()
    for group, key, info, fits in study_rows():
        if group != "T":
            continue
        endpoint = min(fits["E"][0]["fits"], key=lambda c: c["L"])
        grades.append(endpoint["z2"] / info["d_ex"])
        original[key] = info["z2_o"] / info["d_ex"]
        if endpoint["L"] < info["L_o"]:
            better.add(key)
        higher += endpoint["L"] > info["L_o"]
        possible = report.possible(
            [c for m in report.members("portfolio") for r in fits[m] for c in report.task_cands(r)], info, key)
        known += key in better or possible[0]["improved"]

    show("lower objective from a true-plan start", of(len(better), len(grades)), "16 of 18")
    show("better refits flagged by the witness gap", of(sum(flags[k] for k in better), len(better)), "15 of 16")
    show("true-plan refit grade range", f"{rnd(min(grades))}--{rnd(max(grades), 1)}", "0.28--7.0")
    show("higher objective from a true-plan start (E.1 and E.2)", higher, 2)
    show("original estimates with a known lower point", of(known, len(grades)), "17 of 18")
    worst = max(original, key=original.get)
    show("profiled prediction divided by observed noise-free misfit", rnd(misfit_ratio(worst), 0), "156")
    finish()


if __name__ == "__main__":
    main()
