"""Report error tails and failure modes from an estimator grid with one fits.jsonl per cell.

Per cell x s x arm: share of windows with z2 / d_ex above 2 and 10 (s > 0) or not recovered (s = 0); the feasible-witness
gap flag (estimator stopped above min(L_true, L_oracle)), over all windows; and the estimator's identified error
relative to the matched comparator's (literal ratio > 2, matched-fit windows only), split by the gap flag. Each share
carries its range over seeds. Usage: python experiments/est_tails.py results/estimator/grid > tails.md
"""
import json
import os
import sys

import numpy as np

REC_TOL = 1e-5


def rows(grid):
    for d in sorted(os.listdir(grid)):
        f = os.path.join(grid, d, "fits.jsonl")
        if os.path.exists(f):
            for line in open(f):
                r = json.loads(line)
                if r.get("complete") and "arms" in r:
                    yield r


def span(lst, f):
    """Mean of the per-seed shares, with [min-max] over seeds. lst: [(r, a)]; f -> bool array."""
    v = np.asarray(f(lst), float)
    if v.size == 0:
        return "-"
    seeds = np.array([r["seed"] for r, _ in lst])
    per = [v[seeds == sd].mean() for sd in sorted(set(seeds))]
    return f"{np.mean(per):.2f} [{min(per):.2f}-{max(per):.2f}]"


def ratio(r, a):
    """Literal ratio of the estimator's identified error to the matched comparator's: no floor, also at s = 0.
    0 / 0 counts as 1; x / 0 (x > 0) as infinity."""
    e, m = a["est"]["err_id_rel"], a["matched"]["err_id_rel"]
    return (1.0 if e == 0 else np.inf) if m == 0 else e / m


def main(grid):
    data = {}
    for r in rows(grid):
        for arm, a in r["arms"].items():
            data.setdefault((r["cell"], r["s"], arm), []).append((r, a))
    print("# Estimator grid: tails and failure modes\n")
    print("Every share is computed per seed over the windows named in its column; the figure is the mean of the per-seed shares, with [min-max] over seeds. "
          "ratio = the estimator's identified error divided by the matched comparator's (same window, same noise), "
          "literal at every s, with no floor: 0 / 0 counts as 1 and x / 0 (x > 0) as infinity. Ratio columns use only "
          "windows with a matched fit (n in brackets are the windows without one); the other columns use all windows. "
          "gap = feasible-witness gap flag (L_hat above min(L_true, L_oracle) by more than 1e-6 (1 + L)), over all "
          "windows.\n")
    print("| cell | s | arm | n (no matched fit) | z2/d_ex > 2 (s>0) or not recovered (s=0) | z2/d_ex > 10 | gap | "
          "ratio > 2 | ratio > 2 among gap | ratio > 2 among no gap |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for key in sorted(data):
        cell, s, arm = key
        lst = data[key]
        n = len(lst)
        if s > 0:
            bad = span(lst, lambda L: [a["est"]["z2"] / r["d_ex"] > 2 for r, a in L])
            worse = span(lst, lambda L: [a["est"]["z2"] / r["d_ex"] > 10 for r, a in L])
        else:
            bad = span(lst, lambda L: [a["est"]["err_id_inf_rel"] > REC_TOL for r, a in L])  # as est_report
            worse = "-"
        gap = span(lst, lambda L: [bool(a.get("gap_flag")) for r, a in L])
        ok = [(r, a) for r, a in lst if a.get("matched")]
        n_nm = n - len(ok)
        r2 = span(ok, lambda L: [ratio(r, a) > 2 for r, a in L])
        rg = span([x for x in ok if x[1].get("gap_flag")], lambda L: [ratio(r, a) > 2 for r, a in L])
        rn = span([x for x in ok if not x[1].get("gap_flag")], lambda L: [ratio(r, a) > 2 for r, a in L])
        ng = sum(bool(a.get("gap_flag")) for r, a in ok)
        print(f"| {cell} | {s} | {arm} | {n} ({n_nm}) | {bad} | {worse} | {gap} | {r2} | {rg} ({ng}) | {rn} ({len(ok) - ng}) |")


if __name__ == "__main__":
    main(sys.argv[1])
