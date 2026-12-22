"""Re-run stored estimator-grid windows with this code and compare them with the stored fits.

Usage:  python reproduce/rerun_estimator.py CELL,SEED,FAMILY,T [CELL,SEED,FAMILY,T ...] [--procs P]
        e.g. k0.003/12-4,5,constant,8   (reads results/sweep and results/estimator/grid, or $RHPLAN_RESULTS)

Each window is fitted at every stored noise level with eight starts and both arms, as in the grid, and every field
of the stored rows is compared except timings and the build fingerprint. About an hour per window on one core.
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

import est_grade as G  # noqa: E402
from rerun_sample import first_diff  # noqa: E402

SKIP = {"seconds", "setup_s", "fingerprint", "seconds_fit", "seconds_masks", "seconds_oracle"}


def strip(x):
    if isinstance(x, dict):
        return {k: strip(v) for k, v in x.items() if k not in SKIP and not k.startswith("seconds")}
    if isinstance(x, list):
        return [strip(v) for v in x]
    return x


def run(key):
    cell, seed, family, t = key
    stored = {}
    for line in open(os.path.join(G.results("estimator", "grid"), cell.replace("/", "_"), "fits.jsonl")):
        r = json.loads(line)
        if (r["cell"], r["seed"], r["family"], r["t"]) == key:
            stored[r["s"]] = r
    rows = G.run_task((seed, family, cell, t, sorted(stored), G.N_STARTS, list(G.ARMS)))
    rows = {r["s"]: json.loads(json.dumps(r, default=float)) for r in rows}
    out = []
    for s in sorted(stored):
        d = first_diff(strip(stored[s]), strip(rows.get(s, {})))
        out.append((key, s, d))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("windows", nargs="+")
    ap.add_argument("--procs", type=int, default=2)
    a = ap.parse_args()
    keys = []
    for w in a.windows:
        c, s, f, t = w.split(",")
        keys.append((c, int(s), f, int(t)))
    bad = n = 0
    with Pool(a.procs) as pool:
        for res in pool.imap_unordered(run, keys):
            for key, s, d in res:
                n += 1
                bad += d is not None
                print(f"{'same' if d is None else 'DIFFERS'}  {key} s={s}" + (f"  first difference {d}" if d else ""), flush=True)
    print(f"{n - bad} of {n} stored rows reproduced exactly")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
