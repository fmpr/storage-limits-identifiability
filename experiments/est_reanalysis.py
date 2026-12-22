"""Summarise the persistence baseline, error tails and identified dimensions from estimator grid records without new solves.

Truth-free arm only (the headline arm). Sections:
  1. Persistence baseline: the truth-free prior IS persistence (est_grade.arm_priors), and its identified-direction
     error is stored per record as prior_err_rel. Share of windows where the fit is worse than persistence.
  2. Tails at s > 0: mean, p90, p95, max of z2/d_ex for estimator, matched fit and BLUE; share above the
     chi-square 0.99 quantile for d_ex (BLUE's expected share is about 0.01).
  3. Splits by anchor t and by family, pooled over cells: s = 0 recovery share; s > 0 median z2/d_ex and share > 10.
  4. Fully identified windows (d_ex = d_u) and the d_ex / d_u distribution.

Shares are the mean of per-seed shares with [min-max] over seeds (windows share seeds and noise draws; seeds are the
clusters). Medians and quantiles are pooled over windows, with the range of per-seed medians where shown.
Usage: python experiments/est_reanalysis.py results/estimator/grid > reanalysis.md
"""
from __future__ import annotations

import collections
import glob
import json
import os
import sys

import numpy as np
from scipy.stats import chi2

REC_TOL = 1e-5
ARM = "truth_free"


def load(grid):
    out = []
    for f in sorted(glob.glob(os.path.join(grid, "*", "fits.jsonl"))):
        for line in open(f):
            r = json.loads(line)
            if r.get("skipped") or ARM not in r.get("arms", {}):
                continue
            out.append(r)
    return out


def span(rows, flag):
    """Mean of per-seed shares of a 0/1 (or None = excluded) flag, with [min-max] over seeds."""
    by = collections.defaultdict(list)
    for r in rows:
        v = flag(r)
        if v is not None:
            by[r["seed"]].append(float(v))
    per = [np.mean(v) for _, v in sorted(by.items()) if v]
    if not per:
        return "n/a"
    n = sum(len(v) for v in by.values())
    return f"{np.mean(per):.3f} [{min(per):.3f}-{max(per):.3f}] (n={n})"


def med_range(rows, val):
    vals = [(r["seed"], val(r)) for r in rows]
    vals = [(s, v) for s, v in vals if v is not None]
    if not vals:
        return "n/a"
    by = collections.defaultdict(list)
    for s, v in vals:
        by[s].append(v)
    pm = [np.median(v) for v in by.values()]
    return f"{np.median([v for _, v in vals]):.3g} [{min(pm):.3g}-{max(pm):.3g}]"


def zd(r, who):
    a = r["arms"][ARM]
    g = r.get("blue") if who == "blue" else a.get(who)
    return None if not g or "z2" not in g else g["z2"] / r["d_ex"]


def main(grid):
    rows = load(grid)
    cells = sorted({r["cell"] for r in rows})
    p = print
    p(f"# Estimator grid re-analysis (truth-free arm)\n\nSource: `{grid}`, {len(rows)} window x s rows, "
      f"{len({(r['cell'], r['seed'], r['family'], r['t']) for r in rows})} windows. Script: `experiments/est_reanalysis.py`. "
      "Shares: mean of per-seed shares [min-max over seeds] (n = windows). Medians pooled over windows [range of per-seed medians].\n")

    p("## 1. Persistence baseline (the truth-free prior and first start)\n")
    p("| cell | s | fit worse than persistence (identified error) | matched worse than persistence | median fit / persistence error | median persistence error (rel. ref) |")
    p("|---|---|---|---|---|---|")
    for c in cells:
        for s in (0.0, 0.01, 0.1):
            R = [r for r in rows if r["cell"] == c and r["s"] == s]
            a = lambda r: r["arms"][ARM]
            p(f"| {c} | {s} | {span(R, lambda r: a(r)['est']['err_id_rel'] > a(r)['prior_err_rel'])} | "
              f"{span(R, lambda r: (a(r)['matched']['err_id_rel'] > a(r)['prior_err_rel']) if a(r).get('matched') else None)} | "
              f"{med_range(R, lambda r: a(r)['est']['err_id_rel'] / a(r)['prior_err_rel'] if a(r)['prior_err_rel'] > 0 else None)} | "
              f"{med_range(R, lambda r: a(r)['prior_err_rel'])} |")

    p("\n## 2. Tails at s > 0 (z2/d_ex)\n")
    p("BLUE's z2 is chi-square with d_ex degrees of freedom in expectation, so its share above the 0.99 quantile should be about 0.01.\n")
    p("| cell | s | who | mean | p90 | p95 | max | share > chi2_0.99(d_ex)/d_ex | share > 10 |")
    p("|---|---|---|---|---|---|---|---|---|")
    for c in cells:
        for s in (0.01, 0.1):
            R = [r for r in rows if r["cell"] == c and r["s"] == s]
            for who in ("est", "matched", "blue"):
                v = np.array([x for x in (zd(r, who) for r in R) if x is not None])
                q = lambda r: (zd(r, who) > chi2.ppf(0.99, r["d_ex"]) / r["d_ex"]) if zd(r, who) is not None else None
                p(f"| {c} | {s} | {who} | {v.mean():.3g} | {np.quantile(v, .9):.3g} | {np.quantile(v, .95):.3g} | "
                  f"{v.max():.3g} | {span(R, q)} | {span(R, lambda r: (zd(r, who) > 10) if zd(r, who) is not None else None)} |")

    p("\n## 3. Splits, pooled over cells\n")
    for key, label in (("t", "anchor t"), ("family", "family")):
        p(f"### By {label}\n")
        p("| " + label + " | s = 0 recovered (fit) | s = 0 recovered (matched) | s = 0.01 median z2/d | s = 0.01 share > 10 | "
          "s = 0.1 median z2/d | s = 0.1 share > 10 |")
        p("|---|---|---|---|---|---|---|")
        for v in sorted({r[key] for r in rows}):
            R0 = [r for r in rows if r[key] == v and r["s"] == 0.0]
            a = lambda r: r["arms"][ARM]
            cells_ = [f"{span(R0, lambda r: a(r)['est']['err_id_inf_rel'] <= REC_TOL)}",
                      f"{span(R0, lambda r: (a(r)['matched']['err_id_inf_rel'] <= REC_TOL) if a(r).get('matched') else None)}"]
            for s in (0.01, 0.1):
                Rs = [r for r in rows if r[key] == v and r["s"] == s]
                cells_ += [med_range(Rs, lambda r: zd(r, "est")), span(Rs, lambda r: zd(r, "est") > 10)]
            p(f"| {v} | " + " | ".join(cells_) + " |")
        p("")

    p("## 4. Fully identified windows and d_ex / d_u\n")
    W = {(r["cell"], r["seed"], r["family"], r["t"]): r for r in rows if r["s"] == 0.0}
    p("| cell | windows | d_ex = d_u | median d_ex / d_u | min d_ex / d_u |")
    p("|---|---|---|---|---|")
    for c in cells:
        ws = [r for k, r in W.items() if k[0] == c]
        f = np.array([r["d_ex"] / r["d_u"] for r in ws])
        p(f"| {c} | {len(ws)} | {int((f == 1).sum())} | {np.median(f):.2f} | {f.min():.2f} |")
    p("\nFully identified windows only (d_ex = d_u):\n")
    p("| cell | s | n | s = 0 recovered / s > 0 median z2/d | share z2/d > 10 | fit worse than persistence |")
    p("|---|---|---|---|---|---|")
    for c in cells:
        for s in (0.0, 0.01, 0.1):
            R = [r for r in rows if r["cell"] == c and r["s"] == s and r["d_ex"] == r["d_u"]]
            a = lambda r: r["arms"][ARM]
            first = (span(R, lambda r: a(r)["est"]["err_id_inf_rel"] <= REC_TOL) if s == 0
                     else med_range(R, lambda r: zd(r, "est")))
            tail = "-" if s == 0 else span(R, lambda r: zd(r, "est") > 10)
            p(f"| {c} | {s} | {len(R)} | {first} | {tail} | "
              f"{span(R, lambda r: a(r)['est']['err_id_rel'] > a(r)['prior_err_rel'])} |")


if __name__ == "__main__":
    main(sys.argv[1])
