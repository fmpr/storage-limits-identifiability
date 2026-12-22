"""Bound the exact full-plan identification share over all sweep anchors.

The sweep reports shares over complete windows only (method "smooth", exact_kind "exact"). Here every anchor counts:
lower bound = complete windows with d_exact = d_u, plus reduced windows whose lower bound d_lb already equals d_u;
upper bound = lower bound plus every other reduced window (treated as possibly full). Tracking, H' = 10.
Usage: python experiments/sweep_allanchor.py results/sweep > allanchor.md
"""
from __future__ import annotations

import collections
import glob
import json
import os
import sys

HP = 10


def main(root):
    print("| cell | partition | anchors | complete | full (complete) | complete-window share | all-anchor share: lower-upper |")
    print("|---|---|---|---|---|---|---|")
    for f in sorted(glob.glob(os.path.join(root, "*", "*", "episodes.jsonl"))):  # includes n24/<partition>
        c = collections.Counter()
        cell = os.path.relpath(os.path.dirname(f), root)
        for line in open(f):
            e = json.loads(line)
            ep = e["episode"]
            if ep["mode"] != "tracking":
                continue
            d_u = 3 * ep["regions"] if ep["config"] == "H3b1" else None
            part = f"{ep['nodes']}/{ep['regions']}"
            for w in e["windows"]:
                if w["Hp"] != HP:
                    continue
                c["n"] += 1
                if w.get("method") == "smooth" and w.get("exact_kind") == "exact":
                    c["complete"] += 1
                    c["full_c"] += int(w["d_exact"] == d_u)
                else:
                    c["reduced"] += 1
                    c["reduced_full"] += int((w.get("d_lb") or 0) == d_u)
        if not c["n"]:
            continue
        lo = (c["full_c"] + c["reduced_full"]) / c["n"]
        hi = (c["full_c"] + c["reduced"]) / c["n"]
        print(f"| {cell} | {part} | {c['n']} | {c['complete']} | {c['full_c']} | {c['full_c'] / c['complete']:.3f} | "
              f"{lo:.3f}-{hi:.3f} |")


if __name__ == "__main__":
    main(sys.argv[1])
