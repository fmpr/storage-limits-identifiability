"""Compare exact and floating-point strengths on windows with a reliable float spectrum and an exact result.

Usage: python experiments/sweep_exact_crosscheck.py results/sweep

Per cell: windows compared, rank(F) = d_exact everywhere, identical threshold counts at r = 0.1 / 1 / 10, and the
worst relative difference on strengths the exact route keeps above its floor (floored ones are listed separately).
Same window keys and thresholds as sweep_strength_report.py.
"""
import glob
import json
import os
import sys

import numpy as np
from paths import results  # noqa: E402

G = os.path.expanduser(sys.argv[1] if len(sys.argv) > 1 else results("sweep"))
RS = (0.1, 1.0, 10.0)

print("| cell | partition | windows compared | rank(F) = d_exact | threshold counts identical | worst rel. diff "
      "(above floor) | floored exact strengths |")
print("|" + "---|" * 7)
tot = dict(n=0, rank=0, same=0, worst=0.0, floored=0)
for fx in sorted(glob.glob(f"{G}/*/*/strength_exact.jsonl")):
    cell_dir = os.path.dirname(fx)
    c = {}
    for l in open(f"{cell_dir}/episodes.jsonl"):
        E = json.loads(l)["episode"]
        c[(E["seed"], E["family"], E["mode"])] = E["cap_median"] / E["ref_median"]
    n = rank = same = floored = 0
    worst = 0.0
    for l in open(fx):
        r = json.loads(l)
        if r["strength_float"] is None:
            continue
        E = r["episode"]
        thr = c[(E["seed"], E["family"], E["mode"])]
        ge, gf = np.sort(r["strength_exact"])[::-1], np.sort(r["strength_float"])[::-1]
        n += 1
        rank += r["rank_F"] == r["d_exact"]
        same += all(np.sum(ge >= q * thr) == np.sum(gf >= q * thr) for q in RS)
        keep = ge > 0
        floored += int(np.sum(~keep))
        if keep.any():
            worst = max(worst, float(np.max(np.abs(ge[keep] - gf[keep]) / ge[keep])))
    if n:
        cell, part = cell_dir.split("/")[-2:]
        print(f"| {cell} | {part.replace('-', '/')} | {n} | {rank} | {same} | {worst:.2g} | {floored} |")
        for k, v in dict(n=n, rank=rank, same=same, floored=floored).items():
            tot[k] += v
        tot["worst"] = max(tot["worst"], worst)
print(f"| all | | {tot['n']} | {tot['rank']} | {tot['same']} | {tot['worst']:.2g} | {tot['floored']} |")
