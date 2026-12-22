"""Fit and grade plans without oracle masks and compare them with fits on the true piece.

Per window (complete 10-step tracking windows of the saved sweep cells; every step smooth and exact at the truth):
  setup   truth classification per step (exact maps, true masks = strong + weak rows), exact profiled information F
          (sweep_exact_strength.profiled_information), selections E_j, theta_true, persistence.
  noise   a~_t = a_t + sigma eps_t, sigma = s x median action capacity; eps from stream (seed, 6, family), one iid
          N(0, 1) array (T, n_actions) per episode, shared by every window and every s. Not clipped.
  arms    truth-free (headline): prior = persistence (every touched schedule row = Phi s_t), starts = persistence and 7
          draws persistence + 0.3 |persistence| N(0, 1), clipped. Truth-centred: prior = truth + 0.3 |truth| N(0, 1)
          (stream 4), starts = the prior and 7 draws around it. Start draws (stream 5) are shared by the arms.
  fits    est_fit.fit from every start; the estimate is the lowest L.
  compare (a) data-only BLUE on the true piece's affine map, graded on estimable current-plan functionals only;
          (b) matched affine comparator: same piece, mu, prior and theta >= 0, no region conditions;
          (c) oracle-mask fit: the region step with the true masks, from the arm's prior.
  grade   e = E0 theta - c_true; z^2 = e'Fe / sigma^2; |z_i| along F's eigenvectors (exact rank); at s = 0 the
          identified error in reference units. Masks at theta_hat (exact classification) against the truth's, also after
          removing inert weak rows. Feasible-witness gap L(theta_hat) - min(L(truth), L(oracle)). Start agreement.

Usage:
  python experiments/est_grade.py --pilot [--procs 6]
      seed 0, 3 families, k0.0/12-4, anchors 0 and 12, s in {0, 0.01, 0.1}
  python experiments/est_grade.py --cells k0.0/12-4 --seeds 0 --anchors 0 --s 0.01 --out results/estimator/grid
Writes <out>/<cell>/fits.jsonl (one row per window and s).
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [_HERE, os.path.dirname(_HERE)]

from est_fit import NetStep, Window, bounded_ls, fit, oracle_fit  # noqa: E402
from est_reduce import KEYS  # noqa: E402
from core import L_SCHED, SIGMA_PRIOR, T, selections, stream  # noqa: E402
from exact import SMOOTH, lift, masks, sources  # noqa: E402
from episodes import analyse_step, make_episode  # noqa: E402
from sweep_exact_strength import profiled_information  # noqa: E402
from rhplan.executor import execute  # noqa: E402
from rhplan.plans import FAMILIES  # noqa: E402
from rhplan.rollout import forecast  # noqa: E402
from paths import results  # noqa: E402

MU = 1e-6
HP = 10
ANCHORS = (0, 4, 8, 12, 16, 20)
S_LEVELS = (0.0, 0.01, 0.1)
N_STARTS = 8
ARMS = ("truth_free", "truth_centred")
CELLS = {"k0.0/12-4": (4, 0.0), "k0.0/12-6": (6, 0.0), "k0.003/12-4": (4, 3e-3), "k0.003/12-6": (6, 3e-3)}
OUT = results("estimator")
GAP_TOL = 1e-6  # feasible-witness gap counted when above GAP_TOL (1 + L)
REC_TOL = 1e-5  # s = 0: identified current plan recovered to REC_TOL x median region total


SWEEP = results("sweep")


def source_fingerprint():
    """Hash of the estimator sources and the code they rest on (rows from different builds are never mixed)."""
    import hashlib
    h = hashlib.sha256()
    root = os.path.dirname(_HERE)
    for f in ("experiments/est_reduce.py", "experiments/est_fit.py", "experiments/est_grade.py",
              "experiments/sweep_exact_strength.py", "experiments/exact.py", "experiments/episodes.py",
              "experiments/core.py", "rhplan/executor.py", "rhplan/instance.py", "rhplan/plans.py", "rhplan/rollout.py"):
        h.update(open(os.path.join(root, f), "rb").read())
    return h.hexdigest()[:16]


FINGERPRINT = source_fingerprint()


def row_key(r):
    return (r["cell"], r["seed"], r["family"], r["t"], r.get("s"))


def eligible(cell, anchors=ANCHORS):
    """Complete 10-step tracking windows of a saved sweep cell (every step smooth and exact): 574 over the four cells."""
    out = []
    for line in open(os.path.join(SWEEP, cell, "episodes.jsonl")):
        e = json.loads(line)
        if e["episode"]["mode"] != "tracking":
            continue
        assert (e["episode"].get("regime") or {}).get("outlet_reserve") is None, "eligible() is defined for baseline sweep records; an outlet-reserve record was found"
        for w in e["windows"]:
            if w["Hp"] == HP and w["t"] in anchors and w.get("method") == "smooth" and w.get("exact_kind") == "exact":
                out.append((e["episode"]["seed"], e["episode"]["family"], w["t"]))
    return sorted(out)


def regime(kappa, partition="random", reserve=None):
    r = dict(rho=0.01, band_rel=0.02, spread=1.0, edge_prob=None, recovery=False, kappa=kappa)
    if partition != "random":  # Store the partition key only for connected partition arms.
        r["partition"] = partition
    if reserve is not None:  # outlet reserve; the baseline arm carries no key
        r["outlet_reserve"] = reserve
    return r


def episode(seed, family, cell, partition="random", reserve=None):
    R, kappa = CELLS[cell]
    inst, cfg, sched, rcfg, ep = make_episode(seed, family, "H3b1", "tracking", 12, R, False, regime(kappa, partition, reserve))
    xs = [forecast(inst, t, cfg.horizon, rcfg.events) for t in range(int(ep.actions.shape[0]))]
    noise = np.random.default_rng(stream(seed, 6, FAMILIES.index(family))).standard_normal((T, int(inst.n_actions)))
    return inst, cfg, sched, ep, xs, noise


def setup_window(inst, cfg, sched, ep, xs, t, Hp=HP):
    R, K, b = int(inst.n_regions), cfg.n_blocks, cfg.block_len
    d_u = K * R
    Es, cols, cur = selections(cfg, t, Hp, R)
    W = Hp + (K - 1) * b
    theta_true = np.vstack([sched.targets[t + i] for i in range(W)]).ravel()[cols].astype(float)
    steps, scs, Ps, true_acts, Js = [], [], [], [], []
    for j in range(Hp):
        u = sched.plan_at(t + j, cfg)
        res = execute(inst, ep.states[t + j], xs[t + j], u, cfg)
        assert np.allclose(res.a[0], ep.actions[t + j], atol=1e-9), "re-executed truth differs from the log"
        P, sc = analyse_step(inst, cfg, ep.states[t + j], xs[t + j], u, res)
        Ps.append(P)
        scs.append(sc)
        steps.append(NetStep(inst, cfg, ep.states[t + j], xs[t + j]))
    complete = all(sc.status in SMOOTH for sc in scs)
    out = dict(t=t, Hp=Hp, Es=[E.astype(float) for E in Es], cols=cols, theta_true=theta_true, steps=steps,
               complete=complete, statuses=[sc.status for sc in scs], d_u=d_u)
    if not complete:
        return out
    for P, sc in zip(Ps, scs):
        mk = masks(P, set(sc.strong) | set(sc.weak))
        true_acts.append(np.concatenate([mk[k].ravel() for k in KEYS]))
        Js.append(np.array([[float(v) for v in row] for row in sc.Jobs]).reshape(-1, d_u))
    Mq = [row for j in range(Hp) for row in lift(scs[j].Jobs, sources(Es[j]))]
    src0 = [int(np.flatnonzero(Es[0][k])[0]) for k in range(d_u)]  # F rows follow the current-plan order k
    info = profiled_information(Mq, src0)
    Mt = np.vstack([J @ E.astype(float) for J, E in zip(Js, Es)])
    a_log = np.concatenate([ep.actions[t + j] for j in range(Hp)])
    out.update(true_acts=true_acts, J=Js, M=Mt, a_log=a_log, F=info["F"], d_ex=info["rank"], F_eig=info["eigvals"],
               F_basis=info["basis"], E0=Es[0].astype(float), c_true=Es[0].astype(float) @ theta_true,
               persistence=np.tile(np.asarray(inst.Phi, float) @ ep.states[t], W)[cols],
               true_cls=[(list(sc.strong), list(sc.weak), sc.status) for sc in scs])
    return out


def arm_priors(seed, family, t, Hp, cols, R, theta_true, persistence, n_starts=N_STARTS):
    fam = FAMILIES.index(family)
    eps = np.random.default_rng(stream(seed, 4, fam, t, Hp)).standard_normal((L_SCHED, R))
    th_eps = np.array([eps[t + c // R, c % R] for c in cols])
    tc_prior = np.maximum(theta_true + SIGMA_PRIOR * np.abs(theta_true) * th_eps, 0.0)
    E5 = np.random.default_rng(stream(seed, 5, fam, t, Hp)).standard_normal((n_starts - 1, L_SCHED, R))
    se = [np.array([E5[i, t + c // R, c % R] for c in cols]) for i in range(n_starts - 1)]

    def starts(p0):
        return [p0.copy()] + [np.maximum(p0 + SIGMA_PRIOR * np.abs(p0) * e, 0.0) for e in se]

    return {"truth_free": (persistence.copy(), starts(persistence)), "truth_centred": (tc_prior, starts(tc_prior))}


def grade(w, theta, sigma, ref_median):
    """Error of E0 theta in the identified current-plan directions."""
    e = w["E0"] @ np.asarray(theta, float) - w["c_true"]
    proj = w["F_basis"].T @ e  # coordinates along F's eigenvectors (identified subspace, exact rank)
    out = dict(err_id_inf_rel=float(np.max(np.abs(proj), initial=0.0) / ref_median),
               err_id_rel=float(np.linalg.norm(proj) / ref_median), err_full_rel=float(np.linalg.norm(e) / ref_median))
    if sigma > 0:
        out["z2"] = float(e @ w["F"] @ e / sigma ** 2)
        out["z_dir"] = [float(v) for v in np.sqrt(np.maximum(w["F_eig"], 0.0)) * proj / sigma]
    return out


def distance(w, d_theta, sigma, ref_median):
    """Identified-direction distance between two estimates: SE units (s > 0) or reference units (s = 0)."""
    dc = w["E0"] @ d_theta
    if sigma > 0:
        return float(np.sqrt(max(dc @ w["F"] @ dc, 0.0)) / sigma)
    return float(np.linalg.norm(w["F_basis"].T @ dc) / ref_median)


def masks_at(win, ev, w):
    """Exact masks at theta_hat against the truth's, per step: full (strong + weak) and core (inert weak rows removed:
    strong rows only on smooth and inert steps)."""
    locs = win.classify(ev)
    full, core, st = [], [], []
    for l, (s_t, w_t, status_t) in zip(locs, w["true_cls"]):
        st.append(l.status)
        if l.act is None:
            full.append(False)
            core.append(False)
            continue
        full.append(set(l.strong) | set(l.weak) == set(s_t) | set(w_t))
        c_hat = set(l.strong) if l.status in SMOOTH else set(l.strong) | set(l.weak)
        c_true = set(s_t) if status_t in SMOOTH else set(s_t) | set(w_t)
        core.append(c_hat == c_true)
    return dict(steps_equal=int(sum(full)), steps_equal_core=int(sum(core)), window_equal=all(full),
                window_equal_core=all(core), status_hat=st)


def run_task(task):
    seed, family, cell, t, s_levels, n_starts, arms = task
    T0 = time.perf_counter()
    inst, cfg, sched, ep, xs, noise = episode(seed, family, cell)
    w = setup_window(inst, cfg, sched, ep, xs, t)
    base = dict(cell=cell, seed=seed, family=family, t=t, Hp=HP, complete=w["complete"], statuses=w["statuses"])
    if not w["complete"]:
        return [dict(base, skipped="incomplete")]
    cap_med = float(np.median(inst.capacity))
    ref_med = float(np.median(np.asarray(inst.Phi, float) @ np.asarray(inst.s0, float)))
    base.update(d_ex=w["d_ex"], d_u=w["d_u"], dim_theta=int(len(w["cols"])), F_eig=[float(v) for v in w["F_eig"]],
                cap_median=cap_med, ref_median=ref_med, setup_s=round(time.perf_counter() - T0, 2))
    pri = arm_priors(seed, family, t, HP, w["cols"], int(inst.n_regions), w["theta_true"], w["persistence"], n_starts)
    rows = []
    for s in s_levels:
        sigma = s * cap_med
        a_obs = [ep.actions[t + j] + sigma * noise[t + j] for j in range(HP)]
        n_vec = np.concatenate(a_obs) - w["a_log"]
        T1 = time.perf_counter()
        row = dict(base, s=s, sigma=sigma, arms={}, fingerprint=FINGERPRINT)
        # (a) data-only BLUE (arm-free)
        if s > 0:
            delta = np.linalg.lstsq(w["M"], n_vec, rcond=None)[0]
            row["blue"] = grade(w, w["theta_true"] + delta, sigma, ref_med)
        b_true = w["a_log"] - w["M"] @ w["theta_true"]
        for arm in arms:
            prior, starts = pri[arm]
            t1 = time.perf_counter()
            win = Window(w["steps"], w["Es"], a_obs, prior, MU)
            fits = [fit(win, th0) for th0 in starts]
            t_fit = time.perf_counter() - t1
            best = int(np.argmin([f.L for f in fits]))
            fb = fits[best]
            A = dict(prior_err_rel=grade(w, prior, sigma, ref_med)["err_id_rel"],
                     starts=[dict(L=f.L, label=f.label, n_iter=f.n_iter, n_escape=f.n_escape, n_fail=f.n_solver_fail,
                                  n_repair=f.n_repair, seconds=round(f.seconds, 2), fails=f.fails,
                                  model_gap=f.model_gap, near_kink=f.near_kink, unresolved_steps=f.unresolved_steps, forgone=f.forgone, path=[[p[1], p[2], p[3]] for p in f.path],
                                  kinds={k: sum(1 for p in f.path if p[1] == k) for k in {p[1] for p in f.path}},
                                  theta=[float(v) for v in f.theta]) for f in fits],
                     best=best, L_hat=fb.L, label=fb.label, est=grade(w, fb.theta, sigma, ref_med),
                     seconds_fit=round(t_fit, 2), n_exec=win.n_exec)
            # (b) matched affine comparator
            th_m, ok = bounded_ls(w["M"], np.concatenate(a_obs) - b_true, prior, MU)
            A["matched"] = grade(w, th_m, sigma, ref_med) if ok else None
            # (c) oracle-mask fit
            t2 = time.perf_counter()
            ev_o, how = oracle_fit(win, w["true_acts"])
            A["oracle_how"] = how
            A["oracle"] = grade(w, ev_o.theta, sigma, ref_med) if ev_o is not None else None
            A["L_oracle"] = ev_o.L if ev_o is not None else None
            A["L_true"] = win.evaluate(w["theta_true"]).L
            witness = min(v for v in (A["L_true"], A["L_oracle"]) if v is not None)
            A["gap"] = fb.L - witness
            A["gap_flag"] = bool(A["gap"] > GAP_TOL * (1.0 + fb.L))
            A["seconds_oracle"] = round(time.perf_counter() - t2, 2)
            # masks and start agreement
            t3 = time.perf_counter()
            A["masks"] = masks_at(win, win.evaluate(fb.theta), w)
            A["seconds_masks"] = round(time.perf_counter() - t3, 2)
            A["agree"] = [dict(dL=f.L - fb.L, close=bool(f.L - fb.L <= 1e-6 * (1.0 + fb.L)),
                               dist=distance(w, f.theta - fb.theta, sigma, ref_med)) for f in fits]
            row["arms"][arm] = A
        row["seconds"] = round(time.perf_counter() - T1, 2)  # this noise level only; setup is setup_s
        rows.append(row)
    return rows


def tasks_for(cells, seeds, families, anchors, s_levels, n_starts, arms, per_s=False):
    out = []
    for cell in cells:
        for seed, fam, t in eligible(cell, anchors):
            if seed not in seeds or fam not in families:
                continue
            if per_s:
                out += [(seed, fam, cell, t, (s,), n_starts, arms) for s in s_levels]
            else:
                out.append((seed, fam, cell, t, tuple(s_levels), n_starts, arms))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pilot", action="store_true")
    ap.add_argument("--cells", nargs="*", default=list(CELLS))
    ap.add_argument("--seeds", type=int, nargs="*", default=list(range(8)))
    ap.add_argument("--families", nargs="*", default=list(FAMILIES))
    ap.add_argument("--anchors", type=int, nargs="*", default=list(ANCHORS))
    ap.add_argument("--s", type=float, nargs="*", default=list(S_LEVELS))
    ap.add_argument("--starts", type=int, default=N_STARTS)
    ap.add_argument("--arms", nargs="*", default=list(ARMS))
    ap.add_argument("--procs", type=int, default=6)
    ap.add_argument("--out", default=OUT)
    a = ap.parse_args()
    if a.pilot:
        a.cells, a.seeds, a.anchors = ["k0.0/12-4"], [0], [0, 12]
        a.out = os.path.join(OUT, "pilot")
    tasks = tasks_for(a.cells, a.seeds, a.families, a.anchors, a.s, a.starts, tuple(a.arms))
    os.makedirs(a.out, exist_ok=True)
    # Resume only rows with the same source fingerprint and refuse duplicate keys.
    done = set()
    for f in glob.glob(os.path.join(a.out, "*", "fits.jsonl")):
        for line in open(f):
            r = json.loads(line)
            if r.get("fingerprint") != FINGERPRINT:
                sys.exit(f"{f} holds rows of another build ({r.get('fingerprint')} != {FINGERPRINT}): use a new --out")
            done.add(row_key(r))
    tasks = [tk for tk in tasks if any((tk[2], tk[0], tk[1], tk[3], s) not in done for s in tk[4])]
    tasks = [tk[:4] + (tuple(s for s in tk[4] if (tk[2], tk[0], tk[1], tk[3], s) not in done),) + tk[5:] for tk in tasks]
    files = {}
    print(f"{len(tasks)} tasks -> {a.out} (build {FINGERPRINT}; {len(done)} rows already done)", flush=True)
    t0 = time.time()
    with Pool(a.procs) as pool:
        for i, rows in enumerate(pool.imap_unordered(run_task, tasks)):
            for r in rows:
                r.setdefault("fingerprint", FINGERPRINT)
                d = os.path.join(a.out, r["cell"].replace("/", "_"))
                os.makedirs(d, exist_ok=True)
                f = files.setdefault(d, open(os.path.join(d, "fits.jsonl"), "a"))
                f.write(json.dumps(r) + "\n")
                f.flush()
            r = rows[0]
            print(f"[{i + 1}/{len(tasks)}] {r['cell']} seed {r['seed']} {r['family']} t {r['t']} "
                  f"s {[x.get('s') for x in rows]} {[x.get('seconds') for x in rows]} s "
                  f"({(time.time() - t0) / 60:.1f} min)", flush=True)


if __name__ == "__main__":
    main()
