"""Run plan revision forks, measure affine effects and fit the matched comparator on 144 preselected windows.

Arms per window: arm 0 (frozen schedule; asserted to reproduce the grid window bit for bit, and its maps the grid's),
bounded random (level, white) x eps {0.1%, 1%, 5%}, and one executed adverse candidate per eps {0.1%, 1%}.

Matched comparator B. Persistence prior, mu = 1e-6, theta >= 0, on the
affine extension of the pieces of the executed plans (exact classification at u_j; no region conditions, as the grid's
comparator (b)), intercepts b_j = a_j - G_j u_j, under model S on the fork's noisy logs, s in {0, 0.01, 0.1}; the noise
draw is the grid's (stream 6, absolute time), shared by every arm. Re-executed on the fork's states: the maximum action
discrepancy between the executor at theta_B and the affine model; above 1e-6 of median capacity the window-arm is
"affine sensitivity only" (unresolved, kept in the denominator). SSE is the executed data misfit of theta_B. Also
recorded: the unrestricted BLUE on the same response (a cross-check). The affine extension leaves the pieces in weakly
identified directions (schedule rows read only as far-future blocks move far under the 1e-6 ridge at negligible
affine misfit), so many B rows are expected to be unresolved.
B_region (an extra, separately labelled oracle comparator, not B). The same prior and mu restricted to the closure of
the executed pieces: est_fit.oracle_fit (the grid's comparator (c)) with the exact masks at the executed plans, on a
Window of the fork's steps. Inside the closure the executor is affine, so SSE = L - mu ||theta - p||^2 from the
executor. Same discrepancy gate; piece membership (est_reduce.in_piece) recorded. An empty intersection of the
executed pieces ("region_fit_PrimalInfeasible") is a failure specific to this restriction. Its rates are not B's.
nu_f = n_obs - dim(theta).
Unresolved causes: fork terminated (executor infeasible), a non-smooth executed step (no unique piece), the region fit
failing, affine sensitivity.

Usage (with OPENBLAS_NUM_THREADS=1):
    python experiments/rev_matched.py --procs 12 [--limit N] --out results/revisions
Writes <out>/b.jsonl, one row per window. Resume-safe; refuses rows of another build.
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

import est_grade as G  # noqa: E402
import rev_affine as A  # noqa: E402
import rev_fork as F  # noqa: E402
from est_fit import NetStep, Window, bounded_ls, oracle_fit  # noqa: E402
from est_reduce import in_piece  # noqa: E402
from rhplan.executor import execute  # noqa: E402

S_LEVELS = (0.0, 0.01, 0.1)
DISC_TOL = 1e-6  # x median capacity
FINGERPRINT = F.rev_fingerprint()


def arm_list():
    arms = [("arm0", None, 0.0)]
    arms += [(f"{sh}@{e:g}", sh, e) for sh in F.SHAPES for e in F.EPS_RANDOM]
    arms += [(f"adverse@{e:g}", "adverse", e) for e in F.EPS_ADVERSE]
    return arms


def affine_core(Gs, Es, a_exec, u_exec, a_obs, prior, mu):
    """Intercepts at the executed plans, the stacked map, and both fits of the actual revised response:
    BLUE = lstsq(M, y) and BVLS (prior, mu, theta >= 0), y = a_obs - b. Tested by rev_fixtures.py fixture 1."""
    b = F.intercepts(a_exec, Gs, u_exec)
    Mf = F.stack_maps(Gs, Es)
    y = np.concatenate([np.asarray(a, float) for a in a_obs]) - np.concatenate(b)
    th, ok = bounded_ls(Mf, y, prior, mu)
    return dict(b=b, M=Mf, y=y, blue=np.linalg.lstsq(Mf, y, rcond=None)[0], th=th, ok=ok)


def matched_affine(w, fk, maps, a_obs, sigma, inst, cfg, xs, t, steps=None):
    """Matched comparator B: the affine extension, no region conditions, re-executed and gated."""
    Gs, Es = maps["G"], w["Es"]
    core = affine_core(Gs, Es, fk["a"], fk["u"], a_obs, w["persistence"], G.MU)
    b, Mf, y, th, ok = core["b"], core["M"], core["y"], core["th"], core["ok"]
    out = dict(blue=G.grade(w, core["blue"], sigma, w["ref_med"]))
    out["bvls_ok"] = bool(ok)
    if th is None:
        out["unresolved"] = "bvls_failed"
        return out
    out["est"] = G.grade(w, th, sigma, w["ref_med"])
    out["sse_affine"] = float(np.sum((Mf @ th - y) ** 2))
    K, R = cfg.n_blocks, int(inst.n_regions)
    disc, sse = 0.0, 0.0
    for j in range(len(Es)):
        u = (np.asarray(Es[j], float) @ th).reshape(K, R)
        res = execute(inst, fk["states"][j], xs[t + j], u, cfg)
        if res.status != "optimal":
            out["unresolved"] = f"executor_{res.status}_at_theta_B"
            return out
        a = np.asarray(res.a[0], float)
        disc = max(disc, float(np.max(np.abs(a - (b[j] + Gs[j] @ u.ravel())))))
        sse += float(np.sum((a - np.asarray(a_obs[j], float)) ** 2))
    out.update(sse=sse, max_disc_rel=disc / w["cap_med"], affine_sensitivity_only=bool(disc > DISC_TOL * w["cap_med"]))
    if steps is not None:  # piece membership of the returned solution (est_reduce.in_piece), as for B_region
        out["steps_in_piece"] = int(sum(in_piece(st.qp, m_, np.asarray(E, float), th)
                                        for st, m_, E in zip(steps, maps["masks"], Es)))
    if not ok:
        out["unresolved"] = "bvls_not_certified"
    elif out["affine_sensitivity_only"]:
        out["unresolved"] = "affine_sensitivity_only"
    return out


def matched_region(w, fk, maps, win, sigma):
    """B_region (extra comparator): oracle_fit with the exact masks at the executed plans."""
    ev, how = oracle_fit(win, maps["masks"])
    out = dict(how=how)
    if ev is None:
        out["unresolved"] = f"region_fit_{how}"
        return out
    th = ev.theta
    out["est"] = G.grade(w, th, sigma, w["ref_med"])
    out["L"] = ev.L
    out["sse"] = float(ev.L - G.MU * np.sum((th - w["persistence"]) ** 2))
    b = F.intercepts(fk["a"], maps["G"], fk["u"])
    disc = max(float(np.max(np.abs(a0 - (bj + Gj @ (np.asarray(E, float) @ th)))))
               for a0, bj, Gj, E in zip(ev.a0, b, maps["G"], w["Es"]))
    out["max_disc_rel"] = disc / w["cap_med"]
    out["steps_in_piece"] = int(sum(in_piece(st.qp, a, np.asarray(E, float), th)
                                    for st, a, E in zip(win.steps, maps["masks"], w["Es"])))
    out["affine_sensitivity_only"] = bool(disc > DISC_TOL * w["cap_med"])
    if out["affine_sensitivity_only"]:
        out["unresolved"] = "affine_sensitivity_only"
    return out


def run_window(task):
    cell, seed, family, t = task
    T0 = time.perf_counter()
    inst, cfg, sched, ep, xs, noise, w = F.window(cell, seed, family, t)
    K, R, b = cfg.n_blocks, int(inst.n_regions), cfg.block_len
    fk0 = F.fork(inst, cfg, ep, xs, t, w["theta_true"], w["Es"], np.zeros((G.HP, K, R)))
    assert fk0["terminated_at"] is None
    assert np.array_equal(fk0["a"], ep.actions[t:t + G.HP]), "arm 0 does not reproduce the grid actions"
    assert np.array_equal(fk0["states"], ep.states[t:t + G.HP + 1]), "arm 0 does not reproduce the grid states"
    maps0 = F.fork_maps(inst, cfg, xs, t, fk0, w["d_u"])
    assert maps0["smooth"] and all(np.allclose(g, j, rtol=0, atol=1e-12) for g, j in zip(maps0["G"], w["J"])), \
        "arm 0 maps differ from the grid's"
    T1 = time.perf_counter()
    ops = A.operators(w, maps0["jobs"])
    n_obs, dim = int(w["M"].shape[0]), int(len(w["cols"]))
    row = dict(cell=cell, seed=seed, family=family, t=t, d_ex=w["d_ex"], d_u=w["d_u"], dim_theta=dim, n_obs=n_obs,
               nu_f=n_obs - dim, nu_res=ops["nu"], rank_M=ops["rank_M"], lam_star=ops["lam_star"], F_dev=ops["F_dev"],
               ref_med=w["ref_med"], cap_med=w["cap_med"], no_clip_min=w["no_clip_min"], fingerprint=FINGERPRINT,
               ops_seconds=round(time.perf_counter() - T1, 2), arms={}, adverse_search={})
    sig_search = A.S_SEARCH * w["cap_med"]
    adv = {}
    for e in F.EPS_ADVERSE:
        T1 = time.perf_counter()
        r, summ = A.adverse(w, ops, e, sig_search)
        row["adverse_search"][f"{e:g}"] = dict(socps=summ, seconds=round(time.perf_counter() - T1, 2),
                                              found=r is not None)
        adv[e] = r
    for name, shape, e in arm_list():
        T1 = time.perf_counter()
        if shape is None:
            r = np.zeros((G.HP, K, R))
        elif shape == "adverse":
            r = adv[e]
            if r is None:
                row["arms"][name] = dict(eps=e, unresolved="no_adverse_solution")
                continue
        else:
            r = F.random_offsets(seed, family, t, shape, e, w["ref"], K, R, b)
        dep = F.check_offsets(r, w["ref"], e, exact=shape not in (None, "adverse")) if shape else 0.0
        sg = A.surrogate(w, ops, r)
        rec = dict(eps=e, shape=shape, departure=dep, offsets=np.round(r, 15).tolist(),
                   A=dict(err_id_rel=sg["err_id_rel"], bias_energy=sg["bias_energy"], res_energy=sg["res_energy"],
                          lam_res_s01=sg["res_energy"] / sig_search ** 2,
                          lam_bias_s01=sg["bias_energy"] / sig_search ** 2))
        fk = fk0 if shape is None else F.fork(inst, cfg, ep, xs, t, w["theta_true"], w["Es"], r)
        if fk["terminated_at"] is not None:
            rec["unresolved"] = f"fork_terminated_at_{fk['terminated_at']}"
            row["arms"][name] = rec
            continue
        maps = maps0 if shape is None else F.fork_maps(inst, cfg, xs, t, fk, w["d_u"])
        rec["statuses"] = maps["statuses"]
        rec["max_action_shift_rel"] = float(np.max(np.abs(fk["a"] - ep.actions[t:t + G.HP])) / w["cap_med"])
        rec["maps_as_arm0"] = int(sum(g is not None and np.allclose(g, j, rtol=0, atol=1e-12)
                                      for g, j in zip(maps["G"], w["J"])))
        if not maps["smooth"]:
            rec["unresolved"] = "nonsmooth_executed_step"
            row["arms"][name] = rec
            continue
        rec["B"], rec["B_region"] = {}, {}
        steps = [NetStep(inst, cfg, fk["states"][j], xs[t + j]) for j in range(G.HP)]
        for s in S_LEVELS:
            sigma = s * w["cap_med"]
            a_obs = [fk["a"][j] + sigma * noise[t + j] for j in range(G.HP)]
            win = Window(steps, w["Es"], a_obs, w["persistence"], G.MU)
            rec["B"][f"{s:g}"] = matched_affine(w, fk, maps, a_obs, sigma, inst, cfg, xs, t, steps)
            rec["B_region"][f"{s:g}"] = matched_region(w, fk, maps, win, sigma)
        rec["seconds"] = round(time.perf_counter() - T1, 2)
        row["arms"][name] = rec
    row["seconds"] = round(time.perf_counter() - T0, 2)
    return row


def key(r):
    return (r["cell"], r["seed"], r["family"], r["t"])


KEYFIELDS = ("cell", "seed", "family", "t")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--procs", type=int, default=12)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--out", default=os.path.join(F.OUT, "part1"))
    a = ap.parse_args()
    F.require_threads()
    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, "b.jsonl")
    lk = F.lock(path)  # noqa: F841 (held until exit)
    F.repair_tail(path)
    done, failed = F.read_records(path, key, FINGERPRINT)
    tasks = [tk for tk in F.preselected() if tk not in done][: a.limit]
    print(f"{len(tasks)} windows -> {path} (build {FINGERPRINT}; {len(done)} done, {len(failed)} failed before and "
          f"retried)", flush=True)
    t0 = time.time()
    n_fail = 0
    with Pool(a.procs) as pool, open(path, "a") as f:
        for i, row in enumerate(pool.imap_unordered(F.Guarded(run_window, KEYFIELDS), tasks)):
            F.append(f, row)
            if "failed" in row:
                n_fail += 1
                print(f"[{i + 1}/{len(tasks)}] {key(row)} FAILED: {row['failed'].splitlines()[-1]}", flush=True)
                continue
            unres = sum(1 for v in row["arms"].values() if "unresolved" in v)
            print(f"[{i + 1}/{len(tasks)}] {key(row)} {row['seconds']} s, unresolved arms {unres} "
                  f"({(time.time() - t0) / 60:.1f} min)", flush=True)
    print(f"done; {n_fail} failed (rerun to retry; the report counts them as unresolved)", flush=True)


if __name__ == "__main__":
    main()
