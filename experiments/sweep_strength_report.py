"""Report noise-aware plan identification across the sweep.

Usage: python experiments/sweep_strength_report.py results/sweep > report.md

N(r) = number of strengths g >= r * cap_median / ref_median, r = s / tau (noise sd = s x median capacity, a direction
counts if its SE <= tau x median region reference total; only the ratio matters).
r = 0.1: e.g. 1% noise, SE within 10% of a region total; r = 1: 1% / 1%; r = 10: 10% noise, 1% accuracy.
Complete windows = method "smooth" and exact_kind "exact"; reduced windows (a dropped step: lower bounds) are counted
separately, not summarised. "SNR >= 1 / >= 3": share of complete windows with d_exact > 0 whose worst identified
direction has standard error <= s / 1 or s / 3 of the median region total. Seed ranges: per-seed shares or medians
over the 8 seed clusters. Strengths floored to 0 by the exact route are below the numerical floor, not structurally
unidentified.
"""
import glob
import json
import os
import sys

import numpy as np
from paths import results  # noqa: E402

G = os.path.expanduser(sys.argv[1] if len(sys.argv) > 1 else results("sweep"))
RS = (0.1, 1.0, 10.0)
CELLS = [(f"κ {float(d.split('/k')[-1]):g}", d, ("12-12", "12-6", "12-4"))
         for d in sorted(glob.glob(f"{G}/k*"), key=lambda d: float(d.split('/k')[-1]))]
CELLS += [("ρ 1", f"{G}/rho1.0", ("12-12", "12-6", "12-4")), ("24 nodes", f"{G}/n24", ("24-24", "24-12", "24-8"))]

print("| cell | partition | mode | d_u | H' | d exact | N at r = 0.1 / 1 / 10 | full plan: exact / r = 1 "
      "(seed range at r = 1) | worst SNR median (seed range) | SNR >= 1 / >= 3 | windows at H': complete (exact "
      "fallback) / reduced / missing / total |")
print("|" + "---|" * 11)
for name, d, parts in CELLS:
    for part in parts:
        f = f"{d}/{part}/episodes.jsonl"
        if not os.path.exists(f):
            continue
        eps = [json.loads(l) for l in open(f)]
        ex = {}
        fx = f"{d}/{part}/strength_exact.jsonl"
        if os.path.exists(fx):
            for l in open(fx):
                r = json.loads(l)
                E = r["episode"]
                ex[(E["seed"], E["family"], E["mode"], r["t"], r["Hp"])] = r["strength_exact"]
        for mode in ("tracking", "bands"):
            es = [e for e in eps if e["episode"]["mode"] == mode]
            if not es:
                continue
            du = 3 * es[0]["episode"]["regions"]
            for hp in (1, 3, 10):
                rows, n_red, n_bad, n_ex, n_tot = [], 0, 0, 0, 0
                for e in es:
                    E = e["episode"]
                    c = E["cap_median"] / E["ref_median"]
                    for w in e["windows"]:
                        if w["Hp"] != hp:
                            continue
                        n_tot += 1
                        # Complete windows keep every step and have exact counts. Reduced windows carry
                        # exact_kind "lower_bound" and were filtered out before this count.
                        if w.get("method") != "smooth" or w["exact_kind"] != "exact":
                            n_red += 1
                            continue
                        g = w.get("strength")
                        if g is None:  # float unreliable: exact-arithmetic strengths (sweep_exact_strength.py)
                            g = ex.get((E["seed"], E["family"], E["mode"], w["t"], w["Hp"]))
                            if g is None:
                                n_bad += 1
                                continue
                            n_ex += 1
                        g = np.array(g)
                        snr = (g.min() / c) if g.size else 0.0  # worst direction, in units of cap / ref
                        rows.append((E["seed"], w["d_exact"], [int(np.sum(g >= r * c)) for r in RS], snr))
                if not rows:
                    continue
                N = [np.median([x[2][i] for x in rows]) for i in range(len(RS))]
                full_ex = np.mean([x[1] == du for x in rows])
                full1 = np.mean([x[2][1] == du for x in rows])
                seeds = sorted({x[0] for x in rows})
                per1 = [np.mean([x[2][1] == du for x in rows if x[0] == sd]) for sd in seeds]
                pos = [x for x in rows if x[1] > 0]
                snr = np.median([x[3] for x in pos]) if pos else float("nan")
                per_snr = [np.median([x[3] for x in pos if x[0] == sd]) for sd in seeds if any(x[0] == sd for x in pos)]
                hi = [np.mean([x[3] >= t for x in pos]) if pos else float("nan") for t in (1.0, 3.0)]
                print(f"| {name} | {part.replace('-', '/')} | {mode} | {du} | {hp} | "
                      f"{np.median([x[1] for x in rows]):.0f} | {' / '.join(f'{v:.0f}' for v in N)} | "
                      f"{full_ex:.2f} / {full1:.2f} ({min(per1):.2f}-{max(per1):.2f}) | "
                      f"{snr:.3g} ({min(per_snr):.3g}-{max(per_snr):.3g}) | {hi[0]:.2f} / {hi[1]:.2f} | "
                      f"{len(rows)} ({n_ex}) / {n_red} / {n_bad} / {n_tot} |")
