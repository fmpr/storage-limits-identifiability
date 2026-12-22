"""Diagnose whether a fitted plan is a near-zero-residual alias for one window and noise level.

Default case: k0.0/12-4, seed 4, step, t 8, s 0.01 (the worst no-gap tail case). Question: is the estimate a distinct
plan that explains the noise-free logs (an alias candidate), or did the noise move the fit into another piece?

Checks, all on the same window and noise draw as est_grade.run_task:
  1. At the truth and at the truth-free estimates saved for s = 0, 0.01, 0.1: data misfit (SSE) on the noise-free logs
     and on the logs at s, the ridge term mu ||theta - prior||^2 (theta clipped at 0, as the loss does) and the full
     objective (SSE + ridge) on the s logs; graded identified and full current-plan error.
  2. The straight path truth -> estimate(s): misfit on both logs and identified error at 21 points.
  3. Masks at the estimate against the truth's, per step; per-step noise-free action residual.
  4. Refits (est_fit.fit unchanged): noise-free logs from estimate(s) and from the truth (mu = MU); s logs from the
     truth (mu = MU); and unregularised (mu = 0) noise-free refits from the endpoints of the two noise-free mu = MU
     refits, which separate ridge displacement from a distant zero-misfit point.
No classification is made here: alias_summary.py classifies from the full-precision JSON (--json), with the
thresholds stated there. Markdown values are rounded for reading only.
Usage: python experiments/alias_diag.py [cell seed family t s] [--json PATH] > alias.md
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
sys.path.insert(0, os.path.dirname(_HERE))

from est_fit import Window, fit  # noqa: E402
from est_grade import FINGERPRINT, HP, MU, OUT, arm_priors, episode, grade, masks_at, setup_window  # noqa: E402

SCHEMA = 3
DIAG_BUILD = __import__("hashlib").sha256((FINGERPRINT + open(os.path.abspath(__file__)).read()).encode()).hexdigest()[:16]


def main(cell="k0.0/12-4", seed=4, family="step", t=8, s=0.01, json_path=None):
    recs = {}
    for line in open(os.path.join(OUT, "grid-a3", cell.replace("/", "_"), "fits.jsonl")):
        r = json.loads(line)
        if (r["seed"], r["family"], r["t"]) == (seed, family, t) and "skipped" not in r:
            if r["fingerprint"] != FINGERPRINT:
                sys.exit(f"grid row of another build ({r['fingerprint']}, this is {FINGERPRINT})")
            if r["s"] in recs:
                sys.exit(f"duplicate grid row s = {r['s']}")
            recs[r["s"]] = r
    if s not in recs:
        sys.exit(f"no grid row at s = {s} (have {sorted(recs)})")
    inst, cfg, sched, ep, xs, noise = episode(seed, family, cell)
    w = setup_window(inst, cfg, sched, ep, xs, t)
    cap_med = float(np.median(inst.capacity))
    ref_med = float(np.median(np.asarray(inst.Phi, float) @ np.asarray(inst.s0, float)))
    prior, _ = arm_priors(seed, family, t, HP, w["cols"], int(inst.n_regions), w["theta_true"], w["persistence"])["truth_free"]
    sigma = s * cap_med
    a0 = [ep.actions[t + j] for j in range(HP)]
    a1 = [ep.actions[t + j] + sigma * noise[t + j] for j in range(HP)]
    win0, win1 = Window(w["steps"], w["Es"], a0, prior, MU), Window(w["steps"], w["Es"], a1, prior, MU)
    win0_u = Window(w["steps"], w["Es"], a0, prior, 0.0)
    n_obs = sum(a.size for a in a1)

    def ridge(th):
        return MU * float(np.sum((np.maximum(th, 0) - prior) ** 2))

    def misfit(win, th):
        """(Eval, data SSE) on win's logs; SSE = L - mu ||clip(theta) - prior||^2 with win's own mu."""
        ev = win.evaluate(th)
        return ev, ev.L - win.mu * float(np.sum((np.maximum(th, 0) - prior) ** 2))

    def gr(th):
        g = grade(w, th, sigma if sigma > 0 else 1.0, ref_med)
        return dict(err_id_rel=g["err_id_rel"], err_full_rel=g["err_full_rel"],
                    z2_over_d=(g["z2"] / w["d_ex"]) if sigma > 0 and g.get("z2") is not None else None)

    def best_theta(r):
        a = r["arms"]["truth_free"]
        return np.array(a["starts"][a["best"]]["theta"])

    th_true = np.asarray(w["theta_true"], float)
    th_hat = {sv: best_theta(r) for sv, r in sorted(recs.items())}
    F_eig = np.sort(np.asarray(w["F_eig"], float))[::-1]
    lam_min_id = float(F_eig[w["d_ex"] - 1]) if w["d_ex"] > 0 else None  # smallest identified eigenvalue of the profiled F
    res = dict(schema=SCHEMA, build=FINGERPRINT, diag_build=DIAG_BUILD,
               case=dict(cell=cell, seed=seed, family=family, t=t, s=s), lam_min_id=lam_min_id,
               d_ex=w["d_ex"], d_u=w["d_u"], dim=len(th_true), n_obs=n_obs, sigma=sigma, cap_med=cap_med,
               ref_med=ref_med, mu=MU, L_hat_saved=recs[s]["arms"]["truth_free"]["L_hat"],
               gap_flag=recs[s]["arms"]["truth_free"]["gap_flag"], points={}, path=[], refits={})
    p = print
    p(f"# Alias diagnosis: {cell}, seed {seed}, {family}, t {t}, s {s}\n")
    p(f"Build {FINGERPRINT}. d_ex = {w['d_ex']}, d_u = {w['d_u']}, dim theta = {len(th_true)}, observations = {n_obs}, "
      f"sigma(s={s}) = {sigma:.4g}; expected noise misfit at the truth n_obs x sigma^2 = {n_obs * sigma ** 2:.4g}. "
      f"ref_median = {ref_med:.4g}, cap_median = {cap_med:.4g}.\n")
    p("## 1. The truth and the saved estimates\n")
    p(f"| point | SSE noise-free | SSE s = {s} | ridge | full objective s = {s} | identified error / ref | "
      f"full current-plan error / ref | z2/d_ex at s = {s} |")
    p("|---|---|---|---|---|---|---|---|")
    pts = [("truth", th_true)] + [(f"estimate_s{sv:g}", th) for sv, th in th_hat.items()]
    for name, th in pts:
        _, m0 = misfit(win0, th)
        ev1, m1 = misfit(win1, th)
        g = gr(th)
        res["points"][name] = dict(sse0=m0, sse_s=m1, ridge=ridge(th), L_s=ev1.L, **g)
        z = g["z2_over_d"]
        p(f"| {name} | {m0:.4g} | {m1:.4g} | {ridge(th):.3g} | {ev1.L:.6g} | {g['err_id_rel']:.4g} | "
          f"{g['err_full_rel']:.4g} | {'-' if z is None else f'{z:.4g}'} |")

    th1 = th_hat[s]
    p(f"\n## 2. Straight path truth -> estimate(s = {s})\n")
    p(f"| alpha | SSE noise-free | SSE s = {s} | identified error / ref |")
    p("|---|---|---|---|")
    for al in np.linspace(0, 1, 21):
        th = (1 - al) * th_true + al * th1
        _, m0 = misfit(win0, th)
        _, m1 = misfit(win1, th)
        e = gr(th)["err_id_rel"]
        res["path"].append(dict(alpha=float(al), sse0=m0, sse_s=m1, err_id_rel=e))
        p(f"| {al:.2f} | {m0:.4g} | {m1:.4g} | {e:.4g} |")

    p(f"\n## 3. Masks and per-step residuals at estimate(s = {s})\n")
    ev0, _ = misfit(win0, th1)
    mk = masks_at(win0, ev0, w)
    res["masks"] = dict(steps_equal=mk["steps_equal"], steps_equal_core=mk["steps_equal_core"])
    p(f"Steps whose full mask equals the truth's: {mk['steps_equal']} of {HP}; core: {mk['steps_equal_core']}. "
      f"Status per step at the estimate: {mk['status_hat']}.\n")
    p(f"| step j | noise-free residual norm at estimate | noise norm at s = {s} | strong rows truth / estimate | weak rows truth / estimate |")
    p("|---|---|---|---|---|")
    locs = win0.classify(ev0)
    for j in range(HP):
        r0 = float(np.linalg.norm(ev0.a0[j] - a0[j]))
        nn = float(np.linalg.norm(a1[j] - a0[j]))
        st, wk, _ = w["true_cls"][j]
        l = locs[j]
        p(f"| {j} | {r0:.3g} | {nn:.3g} | {len(st)} / {len(l.strong) if l.act is not None else '-'} | "
          f"{len(wk)} / {len(l.weak) if l.act is not None else '-'} |")

    p("\n## 4. Refits\n")
    p("SSE on the refit's own logs; full objective = SSE + its own mu x ridge. Identified error below 1e-4 of reference "
      "is reported as such, not as a return to the truth: residual and identified distance are separate columns.\n")
    p(f"| refit | logs | mu | SSE | ridge at mu = {MU:g} | full objective (SSE + own mu x ridge) | label | "
      f"identified error / ref | full current-plan error / ref | full-schedule distance to start / ref (incl. free nuisance entries) | seconds |")
    p("|---|---|---|---|---|---|---|---|---|---|---|")

    def refit(key, win, start, logs):
        f = fit(win, start)
        _, m = misfit(win, f.theta)
        g = gr(f.theta)
        d_start = float(np.linalg.norm(np.maximum(f.theta, 0) - np.maximum(start, 0)) / ref_med)
        res["refits"][key] = dict(logs=logs, mu=win.mu, sse=m, ridge_at_MU=ridge(f.theta), penalty=f.L - m, L=f.L,
                                  label=f.label, n_iter=f.n_iter, seconds=f.seconds, dist_start_full_rel=d_start,
                                  theta=[float(v) for v in f.theta], **g)
        p(f"| {key} | {logs} | {win.mu:g} | {m:.4g} | {ridge(f.theta):.3g} | {f.L:.6g} | {f.label} | {g['err_id_rel']:.4g} | "
          f"{g['err_full_rel']:.4g} | {d_start:.4g} | {f.seconds:.0f} |")
        return f

    f_ne = refit("nf_from_estimate", win0, th1, "noise-free")
    f_nt = refit("nf_from_truth", win0, th_true, "noise-free")
    refit("noisy_from_truth", win1, th_true, f"s = {s}")
    refit("nf_unreg_from_nf_estimate_end", win0_u, f_ne.theta, "noise-free")
    refit("nf_unreg_from_nf_truth_end", win0_u, f_nt.theta, "noise-free")
    p(f"\nFor comparison: saved L_hat(s = {s}) = {res['L_hat_saved']:.6g} (full objective, mu = {MU:g}); "
      f"witness gap flag {res['gap_flag']}.")
    if json_path:
        with open(json_path, "w") as fh:
            json.dump(res, fh, indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("case", nargs="*")
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    if len(a.case) == 5:
        main(a.case[0], int(a.case[1]), a.case[2], int(a.case[3]), float(a.case[4]), a.json)
    elif not a.case:
        main(json_path=a.json)
    else:
        sys.exit("give cell seed family t s, or nothing")
