#!/usr/bin/env python3
"""Evaluate the exact noise-free SSE along straight segments from fitted plans to the truth.

Evaluation only, no fits. For each segment below, theta(alpha) = (1 - alpha) start + alpha theta_true at N points
(alpha = 0 is the start, alpha = 1 the truth), evaluated on the lambda = 0 (noise-free) logs with mu = 0:
float SSE (Window.evaluate), exact SSE (start_div.exact_L; None = unavailable, an exception = a validity problem),
identified error, float-executor mask hash, and the truth-relative exact masks (steps equal, full and core).

Segments (records in results/alias-test/case<N>/):
  3-cand   case 3, polish|truth|0|0      (polish-truth.jsonl)  the mu = 0 alias candidate (0.31%)
  3-src    case 3, cont|truth|0|1e-06    (cont-truth.jsonl)    its mu = MU source (bit-equal to rev|truth|0)
  4-comp   case 4, polish|comp|0|0       (polish-comp.jsonl)   competitor-branch polished end (~2%)
  4-truth  case 4, polish|truth|0|0      (polish-truth.jsonl)  truth-branch polished end (~1.9%; exact SSE unavailable there)
  5-ctrl   case 5, rev|truth|0|1e-06     (reverse.jsonl)       control: mu = MU truth-start end (0.42%) that the
                                                               mu = 0 polish brought back to the truth (1.8e-5)

Interpretation (exact SSE; float SSE is reported alongside, never read):
  - Monotone non-increasing decrease, within the tie tolerance, down to the truth's SSE = a path to the truth on this
    segment (the start is joined to the truth without a barrier, along this line).
  - Any interior point whose exact SSE rises above the start's exact SSE by more than the tie tolerance = points to a
    separate plan, not proof: a straight segment can leave a curved valley that does reach the truth.
  - Neither (non-monotone, but never above the start): described, not read.
  - Points with the exact loss unavailable are listed; the reading is made on the available points and says how many
    are missing. If the start's own exact SSE is unavailable (4-truth), the rise test uses its float SSE, flagged.
Tie tolerances, both reported, the reading names which one it uses:
  - spec:   1e-6 (1 + L), L = the larger exact SSE of the compared pair (alias_summary.TIE_TOL; about 1e-6
            absolute here, so it cannot resolve rises below about 1e-6, far above the start SSEs on segments 3 and 5);
  - scaled: 1e-6 L + NEG_SSE n_obs cap_med^2 (the driver's SSE round-off floor) -- the one used for the reading.
Checks (any failure is printed and the run exits 1): the case rebuilds to the records' inputs fingerprint; the start
record is usable under the driver's validator; at alpha = 0 the float SSE, exact SSE and mask reproduce the record;
the identified error equals (1 - alpha) x the start's (it is affine in theta and zero at the truth, so it carries no
information beyond that check); at alpha = 1 the exact SSE is 0 to round-off.

Usage:
    python experiments/alias_line_check.py run --out DIR [--procs 6] [--n 101] [--only SEG ...]
    python experiments/alias_line_check.py report --out DIR
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [_HERE, os.path.dirname(_HERE)]

import alias_summary as SM  # noqa: E402
import alias_test as AT  # noqa: E402
from paths import results  # noqa: E402

SRC = results("alias-test")
SEGMENTS = {  # name: (case, file, kind, branch, mu of the record)
    "3-cand": (3, "polish-truth.jsonl", "polish", "truth", 0.0),
    "3-src": (3, "cont-truth.jsonl", "cont", "truth", None),
    "4-comp": (4, "polish-comp.jsonl", "polish", "comp", 0.0),
    "4-truth": (4, "polish-truth.jsonl", "polish", "truth", 0.0),
    "5-ctrl": (5, "reverse.jsonl", "rev", "truth", None),
}


def start_record(name):
    num, fn, kind, branch, mu = SEGMENTS[name]
    case = AT.build_case(("real", num))
    key = AT.kkey(kind, branch, 0.0, case.mu if mu is None else mu)
    rec = AT.Store(os.path.join(SRC, f"case{num}", fn)).get(key)
    if rec is None:
        raise SystemExit(f"{name}: no record {key} in case{num}/{fn}")
    probs = AT.check_rec(case, rec)  # includes the inputs fingerprint: the case rebuilt here is the one the records used
    if probs:
        raise SystemExit(f"{name}: start record {key} not usable: {probs}")
    return case, key, rec


def eval_point(a):
    name, i, n = a
    case, key, rec = start_record(name)
    alpha = i / (n - 1)
    th0 = np.asarray(rec["theta"], float)
    th = np.maximum((1 - alpha) * th0 + alpha * case.theta_true, 0.0)
    win = case.window(0.0, 0.0)
    t0 = time.perf_counter()
    ev = win.evaluate(th)
    out = dict(seg=name, i=i, alpha=alpha, sse=float(ev.L), mask=AT.mask_hash(ev.acts), err_id_rel=case.grade(th)["err_id_rel"])
    try:
        Lx = case.exact(win, th)
        out["sse_x"] = None if Lx is None else float(Lx)
    except Exception as e:  # noqa: BLE001
        out["sse_x"], out["exact_error"] = None, repr(e)[:200]
    dg = case.diag(win, th)
    out.update(steps_equal=dg["steps_equal"], steps_equal_core=dg["steps_equal_core"], status=dg["status_hat"],
               seconds=round(time.perf_counter() - t0, 2))
    return out


def run(out, procs, n, only):
    os.makedirs(out, exist_ok=True)
    names = only or list(SEGMENTS)
    meta = {}
    for nm in names:  # fail fast, before the pool, if any start is not reproducible
        case, key, rec = start_record(nm)
        meta[nm] = dict(case=case.name, key=key, inputs=AT.inputs_id(case), build=case.build, diag_build=AT.DIAG_BUILD,
                        n_obs=case.n_obs, cap_med=case.cap_med, ref_med=case.ref_med, lam_min_id=case.lam_min_id,
                        rec=dict(sse=rec["sse"], sse_x=rec.get("sse_x"), mask=rec["mask"], err_id_rel=rec["err_id_rel"],
                                 label=rec.get("label")))
    json.dump(dict(n=n, segments=meta), open(os.path.join(out, "meta.json"), "w"), indent=1)
    path = os.path.join(out, "points.jsonl")
    done = set()
    if os.path.exists(path):
        done = {(r["seg"], r["i"]) for r in map(json.loads, open(path))}
    tasks = [(nm, i, n) for nm in names for i in range(n) if (nm, i) not in done]
    print(f"{len(tasks)} points to evaluate ({len(done)} already done), {procs} processes", flush=True)
    t0 = time.time()
    with Pool(procs) as pool, open(path, "a") as fh:
        for k, r in enumerate(pool.imap_unordered(eval_point, tasks), 1):
            fh.write(json.dumps(r) + "\n")
            fh.flush()
            if k in (procs, 2 * procs) or k % 50 == 0:
                el = time.time() - t0
                print(f"{k}/{len(tasks)} done, {el:.0f} s, ETA {el / k * (len(tasks) - k) / 60:.1f} min", flush=True)
    return report(out)


def report(out):
    meta = json.load(open(os.path.join(out, "meta.json")))
    rows = [json.loads(x) for x in open(os.path.join(out, "points.jsonl"))]
    n, bad, lines = meta["n"], [], []
    for nm, m in meta["segments"].items():
        R = sorted((r for r in rows if r["seg"] == nm), key=lambda r: r["i"])
        if len(R) != n:
            bad.append(f"{nm}: {len(R)} of {n} points")
            continue
        floor = SM.NEG_SSE * m["n_obs"] * m["cap_med"] ** 2
        tol_spec = lambda a, b: SM.TIE_TOL * (1 + max(a, b))  # noqa: E731
        tol_scaled = lambda a, b: 1e-6 * max(a, b) + floor  # noqa: E731
        r0, r1 = R[0], R[-1]
        # checks
        if abs(r0["sse"] - m["rec"]["sse"]) > 1e-9 * (1 + abs(m["rec"]["sse"])):
            bad.append(f"{nm}: alpha 0 float SSE {r0['sse']:.6g} vs record {m['rec']['sse']:.6g}")
        if (r0["sse_x"] is None) != (m["rec"]["sse_x"] is None) or (
                r0["sse_x"] is not None and abs(r0["sse_x"] - m["rec"]["sse_x"]) > 1e-9 * (1 + abs(m["rec"]["sse_x"]))):
            bad.append(f"{nm}: alpha 0 exact SSE {r0['sse_x']} vs record {m['rec']['sse_x']}")
        if r0["mask"] != m["rec"]["mask"]:
            bad.append(f"{nm}: alpha 0 mask differs from the record's")
        e0 = r0["err_id_rel"]
        worst = max(abs(r["err_id_rel"] - (1 - r["alpha"]) * e0) for r in R)
        if worst > 1e-9 * (1 + e0):
            bad.append(f"{nm}: identified error not affine along the segment ({worst:.3g})")
        if r1["sse_x"] is None or abs(r1["sse_x"]) > floor:
            bad.append(f"{nm}: truth exact SSE {r1['sse_x']} not 0 to round-off ({floor:.3g})")
        bad += [f"{nm}: alpha {r['alpha']:.2f} exact evaluation raised {r['exact_error'][:60]}" for r in R if r.get("exact_error")]
        # readings
        miss = [r["alpha"] for r in R if r["sse_x"] is None]
        av = [r for r in R if r["sse_x"] is not None]
        s_start = r0["sse_x"] if r0["sse_x"] is not None else r0["sse"]
        start_src = "exact" if r0["sse_x"] is not None else "FLOAT (exact unavailable at the start)"
        lines.append(f"\n## {nm}: {m['case']} {m['key']}  (start: err_id {e0:.4g}, SSE float {r0['sse']:.3g} / exact "
                     f"{r0['sse_x'] if r0['sse_x'] is None else format(r0['sse_x'], '.3g')}, label {m['rec']['label']}; "
                     f"round-off floor {floor:.2g})")
        for tname, tol in (("scaled (read)", tol_scaled), ("spec 1e-6(1+L)", tol_spec)):
            ups = [(a["alpha"], b["alpha"], b["sse_x"] - a["sse_x"]) for a, b in zip(av, av[1:])
                   if b["sse_x"] - a["sse_x"] > tol(a["sse_x"], b["sse_x"])]
            above = [(r["alpha"], r["sse_x"]) for r in av if 0 < r["alpha"] < 1 and r["sse_x"] - s_start > tol(r["sse_x"], s_start)]
            if above:
                rd = f"RISE above the start at {len(above)} interior points (max {max(x[1] for x in above):.3g} at alpha " \
                     f"{max(above, key=lambda x: x[1])[0]:.2f}): points to a separate plan, not proof"
            elif not ups:
                rd = "monotone decrease to the truth: a path to the truth on this segment"
            else:
                rd = f"neither: {len(ups)} increases, none above the start (described, not read)"
            lines.append(f"- tolerance {tname}: {rd}; increases between consecutive points: {len(ups)}"
                         + (f" (first at alpha {ups[0][0]:.2f}-{ups[0][1]:.2f}, +{ups[0][2]:.3g})" if ups else ""))
        lines.append(f"- start SSE used for the rise test: {start_src}; exact unavailable at {len(miss)} of {n} points"
                     + (f" (alpha {', '.join(f'{a:.2f}' for a in miss[:12])}{' ...' if len(miss) > 12 else ''})" if miss else ""))
        mk = [(a["alpha"], b["alpha"]) for a, b in zip(R, R[1:]) if a["mask"] != b["mask"]]
        first_truth = next((r["alpha"] for r in R if r["mask"] == r1["mask"] and all(q["mask"] == r1["mask"] for q in R if q["alpha"] >= r["alpha"])), None)
        lines.append(f"- mask changes (float executor): {len(mk)}"
                     + (f", at alpha {', '.join(f'{a:.2f}-{b:.2f}' for a, b in mk[:15])}{' ...' if len(mk) > 15 else ''}" if mk else "")
                     + (f"; truth's mask from alpha {first_truth:.2f} on" if first_truth is not None else ""))
        lines.append("\n| alpha | err_id | SSE float | SSE exact | steps equal (core) | mask |\n|---|---|---|---|---|---|")
        for r in R:
            if r["i"] % 10 == 0 or r["i"] in (1, 2, 5, n - 2) or any(r["alpha"] in p for p in mk):
                lines.append(f"| {r['alpha']:.2f} | {r['err_id_rel']:.4g} | {r['sse']:.3e} | "
                             f"{'n/a' if r['sse_x'] is None else format(r['sse_x'], '.3e')} | {r['steps_equal']} ({r['steps_equal_core']}) | {r['mask'][:6]} |")
    txt = "# Line check: exact noise-free SSE, start -> truth\n" + "\n".join(lines) + \
          ("\n\n## Check failures\n" + "\n".join(f"- {b}" for b in bad) if bad else "\n\nAll checks pass.") + "\n"
    open(os.path.join(out, "report.md"), "w").write(txt)
    print(txt)
    return 1 if bad else 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("run", "report"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--procs", type=int, default=6)
    ap.add_argument("--n", type=int, default=101)
    ap.add_argument("--only", nargs="*")
    a = ap.parse_args()
    sys.exit(run(a.out, a.procs, a.n, a.only) if a.cmd == "run" else report(a.out))


if __name__ == "__main__":
    main()
