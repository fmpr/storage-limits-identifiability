"""Run a truth-start diagnostic on the 12 C1 controls in the frozen start-strategy plan.

Like strategy E on the tail rows, this fits once from theta_true on the truth-free objective using start_div.run_task.
It uses the same window, prior, noise, grading, recheck and record fields as the tail E tasks. The fit checks whether
the misaligned candidates in the controls have higher loss than a truth-start fit.

The plan is read from --plan-dir and authenticated by start_div.load_plan (hash, build, and a fresh plan from the grid
records); nothing is written there. Records go to <out>/runs.jsonl, keyed as in start_div (strategy "E", part 0), with
the start_div build (fingerprint), this file's build (ec_build), the plan id and the case group. Resume-safe; a record of
another build, plan or key outside the 12 tasks is refused (new --out).

Usage (with OPENBLAS_NUM_THREADS=1):
    python experiments/start_div_econtrols.py --out results/start-div-econtrols [--plan-dir results/start-div-full] [--procs N]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import socket
import sys
import time
from multiprocessing import Pool

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [_HERE, os.path.dirname(_HERE)]

import start_div as S  # noqa: E402
from rev_fork import append, lock, read_records, repair_tail, require_threads  # noqa: E402
from paths import results  # noqa: E402

PLAN_DIR = results("start-div-full")
EC_BUILD = hashlib.sha256((S.FINGERPRINT + open(os.path.abspath(__file__), "rb").read().decode()).encode()).hexdigest()[:16]


class Task:
    """Picklable worker: start_div.run_task plus the case group and this build; an exception becomes a failure record."""

    def __call__(self, payload):
        group, task = payload
        t0 = time.perf_counter()
        try:
            rec = S.run_task(task)
        except Exception:  # noqa: BLE001
            import traceback
            rec = dict(zip(S.KEYFIELDS, task), failed=traceback.format_exc(limit=8), fingerprint=S.FINGERPRINT,
                       plan_id=task[-1], seconds=round(time.perf_counter() - t0, 3), host=socket.gethostname())
        rec.update(group=group, ec_build=EC_BUILD)
        return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--plan-dir", default=PLAN_DIR)
    ap.add_argument("--procs", type=int, default=12)
    a = ap.parse_args()
    if os.path.realpath(a.out) == os.path.realpath(a.plan_dir):
        sys.exit("--out must differ from --plan-dir to preserve the start-diversity records")
    require_threads()
    frozen = S.load_plan(a.plan_dir)
    pid = frozen["plan_id"]
    cases = [(c[0], tuple(c[1:])) for c in frozen["cases"] if c[0].startswith("C1")]
    assert len(cases) == 12, len(cases)
    planned = {k + ("E", 0): g for g, k in cases}
    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, "runs.jsonl")
    lk = lock(path)  # noqa: F841
    repair_tail(path)
    done, failed = read_records(path, S.task_key, S.FINGERPRINT)
    for k, r in list(done.items()) + list(failed.items()):
        if k not in planned or r.get("plan_id") != pid or r.get("ec_build") != EC_BUILD:
            sys.exit(f"{path}: record {k} is outside this run (task, plan or build): new --out")
    todo = [tk for tk in planned if tk not in done]
    print(f"{len(todo)} E tasks on C1 controls -> {path} (start_div build {S.FINGERPRINT}, ec build {EC_BUILD}, plan "
          f"{pid}, host {socket.gethostname()}; {len(done)} done, {len(failed)} failed before and retried)", flush=True)
    payload = [(planned[tk], tk + (frozen["rows"][json.dumps(list(tk[:5]))], pid)) for tk in todo]
    t0 = time.time()
    with Pool(min(a.procs, max(1, len(payload)))) as pool, open(path, "a") as f:
        for i, rec in enumerate(pool.imap_unordered(Task(), payload)):
            append(f, rec)
            tag = "FAILED " + rec["failed"].splitlines()[-1] if "failed" in rec else f"{rec['seconds']} s"
            print(f"[{i + 1}/{len(payload)}] {S.task_key(rec)} {tag} ({(time.time() - t0) / 60:.1f} min)", flush=True)


if __name__ == "__main__":
    main()
