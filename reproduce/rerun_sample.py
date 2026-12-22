"""Re-run stored closed-loop episodes with this code and compare them with the stored records.

Usage:  python reproduce/rerun_sample.py CELL_DIR [CELL_DIR ...] [--per-cell N] [--procs P]
        CELL_DIR is a directory with an episodes.jsonl, e.g. results/sweep/k0.0/12-4 or results/connected/connected/k0.0/12-6

For each cell, N episodes are drawn at random (fixed seed) and re-run from their stored task (network seed, plan type,
mode, configuration, size, regime). Every field of the episode, step and window records is compared, except timings.
Fields that this version records and the stored build did not are listed, not compared. Floats must agree
exactly; the comparison prints the first differing field of each episode that does not match.
Set OPENBLAS_NUM_THREADS=1 (as for the stored runs): multithreaded BLAS can change the last bits of a solve.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
from multiprocessing import Pool

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "experiments"))
sys.path.insert(0, os.path.dirname(HERE))

ADDED: set[str] = set()
TIMING = {"sec", "seconds", "time", "timing", "t_wall", "elapsed", "profile"}


def strip(x):
    if isinstance(x, dict):
        return {k: strip(v) for k, v in x.items() if k not in TIMING and not k.startswith(("sec_", "time_", "t_"))
                or k == "t_eff"}
    if isinstance(x, list):
        return [strip(v) for v in x]
    return x


def first_diff(a, b, path=""):
    if type(a) is not type(b) and not (isinstance(a, (int, float)) and isinstance(b, (int, float))):
        return f"{path}: type {type(a).__name__} vs {type(b).__name__}"
    if isinstance(a, dict):
        for k in sorted(set(a) | set(b)):
            if k not in b:
                return f"{path}/{k}: missing in the rerun"
            if k not in a:  # a field this version records and the stored build did not
                ADDED.add(f"{path}/{k}".split("[")[0])
                continue
            d = first_diff(a[k], b[k], f"{path}/{k}")
            if d:
                return d
        return None
    if isinstance(a, list):
        if len(a) != len(b):
            return f"{path}: length {len(a)} vs {len(b)}"
        for i, (x, y) in enumerate(zip(a, b)):
            d = first_diff(x, y, f"{path}[{i}]")
            if d:
                return d
        return None
    return None if a == b else f"{path}: {a!r} vs {b!r}"


def task_of(E):
    return (E["seed"], E["family"], E["mode"], E["config"], E["nodes"], E["regions"], E.get("nested", False), E["regime"])


def rerun(args):
    cell, stored = args
    from episodes import run_episode
    new = json.loads(json.dumps(run_episode(task_of(stored["episode"])), default=float))
    d = first_diff(strip(stored), strip(new))
    E = stored["episode"]
    return cell, (E["seed"], E["family"], E["mode"]), d, sorted(ADDED)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cells", nargs="+")
    ap.add_argument("--per-cell", type=int, default=2)
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--seed", type=int, default=2026)
    a = ap.parse_args()
    rng = random.Random(a.seed)
    tasks = []
    for cell in a.cells:
        recs = [json.loads(l) for l in open(os.path.join(cell, "episodes.jsonl"))]
        recs = [r for r in recs if not r["episode"].get("excluded")]
        for r in rng.sample(recs, min(a.per_cell, len(recs))):
            tasks.append((cell, r))
    bad = 0
    with Pool(a.procs) as pool:
        added = set()
        for cell, key, d, add in pool.imap_unordered(rerun, tasks):
            added.update(add)
            bad += d is not None
            print(f"{'same' if d is None else 'DIFFERS'}  {cell}  {key}" + (f"  first difference {d}" if d else ""), flush=True)
    print(f"{len(tasks) - bad} of {len(tasks)} episodes reproduced exactly on every stored field")
    if added:
        print("fields recorded by this version but not in the stored records:", ", ".join(sorted(added)))
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
