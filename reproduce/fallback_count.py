"""Count how often the executor's bound-relaxation retry fires (Supplement F).

Usage:  python reproduce/fallback_count.py [--procs P] EPISODES.jsonl [EPISODES.jsonl ...]
        e.g. python reproduce/fallback_count.py --procs 16 $(find results/sweep results/connected results/outlets \
                 -name episodes.jsonl)

The executor solves each day's programme once and, only if that solve returns no point, retries with the hard bounds
relaxed by 4e-9, 4e-8 and 4e-7. The records do not say whether the retry fired, so this script rebuilds every stored
episode with a counter on the solver and reports, per file and in total, the number of executor calls, of solves
and of solves that returned no point (each of which would trigger the retry). It also checks that each rebuilt episode reproduces the logged mean action norm.
For the paper's records: 2,193 episodes, 65,790 calls, no retry.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from multiprocessing import Pool

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "experiments"))
sys.path.insert(0, os.path.dirname(HERE))

import numpy as np  # noqa: E402

import rhplan.executor as ex  # noqa: E402
from episodes import make_episode  # noqa: E402

COUNT = {"solves": 0, "none": 0}
_solve = ex._solve_ipm


def _counted(qp):
    z, y = _solve(qp)
    COUNT["solves"] += 1
    COUNT["none"] += z is None
    return z, y


ex._solve_ipm = _counted


def rebuild(line):
    """Rebuild one episode; return (days, solves, solves with no point, action norm reproduced).
    A solve with no point is what triggers the retry, so the retry fired iff the third count is positive."""
    e = json.loads(line)["episode"]
    s0, n0 = COUNT["solves"], COUNT["none"]
    *_, ep = make_episode(e["seed"], e["family"], e["config"], e["mode"], e["nodes"], e["regions"],
                          e.get("nested", False), e["regime"])
    days = len(ep.actions)
    l2 = float(np.mean(np.linalg.norm(ep.actions.reshape(days, -1), axis=1)))
    return days, COUNT["solves"] - s0, COUNT["none"] - n0, l2 == e["action_l2_mean"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--procs", type=int, default=1)
    a = ap.parse_args()
    tot = np.zeros(5, int)
    with Pool(a.procs) as pool:
        for f in sorted(a.files):
            rows = pool.map(rebuild, [ln for ln in open(f) if ln.strip()])
            days, solves, none, same = (sum(r[i] for r in rows) for i in range(4))
            c = np.array([len(rows), days, solves, none, len(rows) - same])
            tot += c
            print(f"{f}: {c[0]} episodes, {c[1]} executor calls, {c[2]} solves, {c[3]} solves with no point, "
                  f"{c[4]} episodes with a different mean action norm", flush=True)
    print(f"TOTAL: {tot[0]} episodes, {tot[1]} executor calls, {tot[2]} solves, {tot[3]} solves with no point "
          f"(each would trigger the retry), {tot[4]} episodes with a different mean action norm")


if __name__ == "__main__":
    main()
