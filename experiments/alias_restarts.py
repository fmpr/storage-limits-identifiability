#!/usr/bin/env python3
"""Fit perturbed starts around the case 3 alias candidate and the case 5 control.

Use est_fit.fit via alias_test (build_case, point), with mu = 0 on the lambda = 0 (noise-free) logs, as for the
alias-test polish. The input records are in results/alias-test/case<N>/.

Centres:
  case 3  polish|truth|0|0    (polish-truth.jsonl)  the alias candidate: identified error 0.307%, exact SSE 7.4e-10, stall/3 it
  case 5  rev|truth|0|1e-06   (reverse.jsonl)       control: the mu = MU end (0.42%) whose polish ended 1.78e-5 from the truth

Perturbations (8 per centre, same rule and seeds for both centres; dimensions differ, 48 vs 72, so the vectors differ):
  theta_start = max(centre + delta, 0),  delta = eps x ref_med x z / ||z||_2,  z ~ N(0, I_p) from
  numpy default_rng(seed); eps = 1e-3 for seeds 0-3 and 1e-2 for seeds 4-7 (8 distinct directions).
  So ||delta||_2 = eps x ref_med exactly before clipping (Euclidean norm over the whole schedule theta, in units of
  ref_med, the same norm as the records' dist_start_theta). Clipping at 0 never binds here (smallest centre entry 4.35
  vs |delta| <= 0.15); the clipped norm is recorded. In identified terms these starts
  lie 0.02-0.06% (eps 1e-3) and 0.2-0.55% (eps 1e-2) from the centre, against the candidate's 0.31% from the truth.
Check fits for reproducibility: case 3 refit from its source
  cont|truth|0|1e-06 must reproduce the candidate, case 5 refit from rev|truth|0|1e-06 must reproduce polish|nf_truth|0|0
  (theta to 1e-9 relative, same label and n_iter).

Recorded per endpoint: exact and float SSE, identified (and full) error, label, n_iter, mask hash, diag (status per step,
truth-relative masks, per-step residuals), identified distance to the centre and to its start; the start's own
float and exact SSE.

Interpretation (identified error relative to the median region reference, as in the alias test):
  Control first. Every one of the 8 case 5 ends must have identified error <= 1.78183e-5 (its existing polish). If any
  does not, the case 3 result is not read (described only).
  Case 3, if the control passes:
  - At least one end within 1e-4 identified error of the truth: "recovery near the truth from nearby" (k of 8 reported),
    never "a descent path from the candidate": perturbed starts differ from the candidate and record no path.
  - All 8 ends at >= 0.1% identified error, each with exact SSE <= 7.4e-10, every step resolved (no "unresolved" in
    status_hat) and label local_min_tol: "a stronger alias candidate", not proof.
  - Anything else (mixed ends, failures, unavailable exact SSE, higher exact SSE): described, not read.

Checks (any failure printed, exit 1, readings marked not read): the case rebuilds to the records' inputs fingerprint
(check_rec on each centre); each centre's float SSE reproduces its record; every endpoint record passes validate_point;
the two check fits reproduce.

Usage:
    python experiments/alias_restarts.py run --out DIR [--procs 6]
    python experiments/alias_restarts.py report --out DIR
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

import alias_test as AT  # noqa: E402
from paths import results  # noqa: E402

SRC = results("alias-test")
CENTRES = {3: ("polish-truth.jsonl", "polish|truth|0|0"), 5: ("reverse.jsonl", "rev|truth|0|1e-06")}
CHECKS = {3: (("cont-truth.jsonl", "cont|truth|0|1e-06"), ("polish-truth.jsonl", "polish|truth|0|0")),
          5: (("reverse.jsonl", "rev|truth|0|1e-06"), ("polish-nf_truth.jsonl", "polish|nf_truth|0|0"))}
PERTS = [(1e-3, s) for s in range(4)] + [(1e-2, s) for s in range(4, 8)]
CTRL_BAR = 1.78182979432242e-05   # case 5 polish|nf_truth|0|0 err_id_rel
NEAR_TRUTH = 1e-4
FAR = 1e-3
CAND_SSE_X = 7.388851515138253e-10
# Records are stored with kind "polish", so validate_point demands the alias-test mu-switch fields for movement
# from the polish source. Perturbed restarts do not carry those fields. Ignore that validation problem only.
MU_SWITCH = "mu-switch movement missing or non-finite"


def valid(r):
    return r is not None and "theta" in r and not [q for q in r.get("problems", []) if q != MU_SWITCH]


def load(num, fn, key):
    case = AT.build_case(("real", num))
    rec = AT.Store(os.path.join(SRC, f"case{num}", fn)).get(key)
    if rec is None:
        raise SystemExit(f"case{num}: no record {key} in {fn}")
    probs = AT.check_rec(case, rec)
    if probs:
        raise SystemExit(f"case{num}: record {key} not usable: {probs}")
    return case, rec


def start_theta(case, centre, eps, seed):
    z = np.random.default_rng(seed).standard_normal(len(centre))
    raw = centre + eps * case.ref_med * z / np.linalg.norm(z)
    return np.maximum(raw, 0.0), int(np.sum(raw < 0))


def task(a):
    num, tag, eps, seed = a
    if tag == "check":
        (fn, key), _ = CHECKS[num]
        case, src = load(num, fn, key)
        st, nclip = np.asarray(src["theta"], float), 0
    else:
        case, src = load(num, *CENTRES[num])
        st, nclip = start_theta(case, np.asarray(src["theta"], float), eps, seed)
    win0 = case.window(0.0, 0.0)
    s_ev = float(win0.evaluate(st).L)
    try:
        s_x = case.exact(win0, st)
    except Exception as e:  # noqa: BLE001
        s_x = f"raised {e!r}"[:200]
    r = AT.fit_point(case, "polish", f"armC-{tag}", 0.0, 0.0, st)
    cen = np.asarray(AT.Store(os.path.join(SRC, f"case{num}", CENTRES[num][0])).get(CENTRES[num][1])["theta"], float)
    r.update(case_num=num, tag=tag, eps=eps, seed=seed, n_clipped=nclip,
             start_norm_rel=float(np.linalg.norm(st - cen) / case.ref_med), start_dist_id_centre=case.dist(st, cen)[0],
             start_err_id=case.grade(st)["err_id_rel"], start_sse=s_ev, start_sse_x=s_x)
    if "theta" in r:
        r["end_dist_id_centre"] = case.dist(np.asarray(r["theta"]), cen)[0]
    return r


def run(out, procs):
    os.makedirs(out, exist_ok=True)
    meta = {}
    for num, (fn, key) in CENTRES.items():  # fail fast: centres usable, float SSE reproduces
        case, rec = load(num, fn, key)
        L = float(case.window(0.0, 0.0 if rec["mu"] == 0.0 else rec["mu"]).evaluate(np.asarray(rec["theta"])).L)
        meta[num] = dict(key=key, inputs=AT.inputs_id(case), ref_med=case.ref_med, p=len(rec["theta"]),
                         rec_L=rec["L"], L_eval=L, rec_err_id=rec["err_id_rel"], rec_sse_x=rec.get("sse_x"))
    json.dump(dict(perts=PERTS, centres=meta), open(os.path.join(out, "meta.json"), "w"), indent=1)
    path = os.path.join(out, "ends.jsonl")
    done = {(r["case_num"], r["tag"]) for r in map(json.loads, open(path))} if os.path.exists(path) else set()
    tasks = [(n, "check", 0.0, -1) for n in CENTRES] + [(n, f"e{eps:g}-s{s}", eps, s) for n in CENTRES for eps, s in PERTS]
    tasks = [t for t in tasks if (t[0], t[1]) not in done]
    print(f"{len(tasks)} fits to run ({len(done)} done), {procs} processes", flush=True)
    t0 = time.time()
    with Pool(procs) as pool, open(path, "a") as fh:
        for k, r in enumerate(pool.imap_unordered(task, tasks), 1):
            fh.write(json.dumps(r) + "\n")
            fh.flush()
            print(f"{k}/{len(tasks)} case{r['case_num']} {r['tag']}: {r.get('label')} it {r.get('n_iter')} "
                  f"err_id {r.get('err_id_rel', float('nan')):.3g}, {time.time() - t0:.0f} s", flush=True)
    return report(out)


def fmt(x, f=".3g"):
    return "n/a" if x is None else (x if isinstance(x, str) else format(x, f))


def report(out):
    meta = json.load(open(os.path.join(out, "meta.json")))
    R = {(r["case_num"], r["tag"]): r for r in map(json.loads, open(os.path.join(out, "ends.jsonl")))}
    bad, lines = [], []
    for num, m in meta["centres"].items():
        if abs(m["L_eval"] - m["rec_L"]) > 1e-9 * (1 + abs(m["rec_L"])):
            bad.append(f"case{num}: centre float L {m['L_eval']:.6g} vs record {m['rec_L']:.6g}")
    for num in (3, 5):
        _, (fn, key) = CHECKS[num]
        ref = AT.Store(os.path.join(SRC, f"case{num}", fn)).get(key)
        c = R.get((num, "check"))
        if c is None or "theta" not in c:
            bad.append(f"case{num}: check fit missing or failed")
        else:
            d = np.linalg.norm(np.array(c["theta"]) - np.array(ref["theta"])) / (1 + np.linalg.norm(ref["theta"]))
            if d > 1e-9 or c["label"] != ref["label"] or c["n_iter"] != ref["n_iter"]:
                bad.append(f"case{num}: check fit does not reproduce {key} (theta rel {d:.2g}, {c['label']}/{c['n_iter']} "
                           f"vs {ref['label']}/{ref['n_iter']})")
    ends = {n: [R.get((n, f"e{eps:g}-s{s}")) for eps, s in PERTS] for n in (3, 5)}
    for n, E in ends.items():
        for (eps, s), r in zip(PERTS, E):
            if r is None:
                bad.append(f"case{n} e{eps:g}-s{s}: missing")
            elif [q for q in r.get("problems", []) if q != MU_SWITCH]:
                bad.append(f"case{n} e{eps:g}-s{s}: {r.get('problems')}")
    for n in (3, 5):
        lines.append(f"\n## case {n} (centre {meta['centres'][str(n)]['key']}, err_id {meta['centres'][str(n)]['rec_err_id']:.4g})\n"
                     "| start | start err_id | start dist to centre (id) | start SSE x | end err_id | end dist to centre (id) | "
                     "SSE float | SSE exact | label | n_iter | unresolved steps | steps equal (core) | mask |\n|" + "---|" * 13)
        for tag in ["check"] + [f"e{eps:g}-s{s}" for eps, s in PERTS]:
            r = R.get((n, tag))
            if r is None or "theta" not in r:
                lines.append(f"| {tag} | failed or missing |" + " |" * 11)
                continue
            dg = r.get("diag", {})
            unres = [i for i, x in enumerate(dg.get("status_hat", [])) if x == "unresolved"]
            lines.append(f"| {tag} | {r['start_err_id']:.3g} | {r['start_dist_id_centre']:.2g} | {fmt(r['start_sse_x'])} | "
                         f"{r['err_id_rel']:.3g} | {r.get('end_dist_id_centre', float('nan')):.2g} | {r['sse']:.3g} | "
                         f"{fmt(r['sse_x'])} | {r['label']} | {r['n_iter']} | {unres or '-'} | "
                         f"{dg.get('steps_equal')} ({dg.get('steps_equal_core')}) | {r['mask'][:6]} |")
    # readings
    ok5 = all(valid(r) and r["err_id_rel"] <= CTRL_BAR for r in ends[5])
    n5 = sum(1 for r in ends[5] if valid(r) and r["err_id_rel"] <= CTRL_BAR)
    lines.append(f"\n## Readings\n- Control (case 5): {n5} of 8 ends within {CTRL_BAR:.3g} of the truth: "
                 + ("PASS" if ok5 else "FAIL, so the case 3 result is not read"))
    E3 = ends[3]
    good = [r for r in E3 if valid(r)]
    near = [r for r in good if r["err_id_rel"] <= NEAR_TRUTH]
    strong = len(good) == 8 and all(
        r["err_id_rel"] >= FAR and r["sse_x"] is not None and r["sse_x"] <= CAND_SSE_X and r["label"] == "local_min_tol"
        and "unresolved" not in r.get("diag", {}).get("status_hat", ["unresolved"]) for r in good)
    if not ok5:
        rd = "not read (control failed); described only"
    elif near:
        rd = f"recovery near the truth from nearby ({len(near)} of 8 ends within {NEAR_TRUTH:g}); not a descent path from the candidate"
    elif strong:
        rd = "a stronger alias candidate (all 8 ends >= 0.1%, exact SSE <= 7.4e-10, every step resolved, local_min_tol); not proof"
    else:
        rd = "neither: described, not read"
    lines.append(f"- Case 3: {rd}")
    if bad:
        lines.append("- Check failures exist: readings are NOT to be read until resolved.")
    txt = "# Arm C: perturbed restarts at mu = 0, noise-free logs\n" + "\n".join(lines) + \
          ("\n\n## Check failures\n" + "\n".join(f"- {b}" for b in bad) if bad else "\n\nAll checks pass.") + "\n"
    open(os.path.join(out, "report.md"), "w").write(txt)
    print(txt)
    return 1 if bad else 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("run", "report"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--procs", type=int, default=6)
    a = ap.parse_args()
    sys.exit(run(a.out, a.procs) if a.cmd == "run" else report(a.out))


if __name__ == "__main__":
    main()
