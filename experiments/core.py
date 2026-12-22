"""Measure local identification and recovery of the current plan in closed-loop tracking windows.

Question. A window of H' logged steps (t .. t+H'-1). How much of the CURRENT plan plan_at(t) do the executed
actions identify, under
  F  one fixed plan u for the whole window;
  S  the schedule window theta = q[t : t+W], W = H' + (K-1) b, plan_at(t+j)[k] = q[t+j+k b].

Episode generation:
  * Random streams. One SeedSequence per purpose, keyed (ROOT, seed, purpose, ...): instance, event, schedule
    (per family), process noise, prior (per window). Instance, event and noise are shared by every family and
    every executor config of a seed, so families and configs are paired comparisons.
  * Same forcing for every family: one inflow event per seed (start ~ U[6, T-10], 4 steps, 2 random nodes, x2).
  * Schedules are long enough never to clamp (asserted). step_time ~ U[4, T-6] so steps fall inside episodes.
  * Windows are classified by EXPOSURE (does the plan change inside the window), not by family label.
  * Common anchors t = 0 .. T - max(H') for every H'. Episodes (seed x family x config) are replication units.

Measures, per window:
  exact   d_exact   = rank(E0) - rank(E0 N), N = null(M_S): current-plan directions identified exactly under S.
          Computed as rank(M) + rank(E0) - rank([M; E0]) over the rationals, via ranks modulo three 31-bit primes
          (rank mod p <= rank over Q; we take the max and flag disagreement). In tracking mode the local Jacobian
          depends only on the active set, and with rho = 1/100 the KKT system is integer after scaling by 1/(2 rho).
          d_known   = rank(M_S restricted to current-plan columns): S with the nuisance tail known (oracle).
          rank_F    = rank of F's stacked Jacobian at the truth (u = plan_at(t), a hypothetical comparator), and at
                      F's fitted plan (recovery windows only).
  approx  sines of the principal angles between the current-plan coordinates and rowspace(M_S), with rank(M_S)
          taken from the exact count (no cutoff). Counts at 1e-6, 1e-8, 1e-10. The size of the unidentified
          component of each current-plan direction.
  recovery (H' in REC_HPS): oracle-assisted KKT fits (kkt_window.window_fit, true active masks) under F and S.
          Residuals, F feasibility, error in the exactly identified and the pinned (sine <= 1e-8) directions.

Usage: python experiments/core.py --selftest
       python experiments/core.py --seeds 8 --out results/core [--procs 14]
The episode run writes driver.json and summary.md to the output directory.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from fractions import Fraction
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from rhplan.executor import ExecutorConfig, _validate_config, expand_plan  # noqa: E402
from rhplan.identify import _linear_system, identify  # noqa: E402
from rhplan.instance import generate_instance  # noqa: E402
from rhplan.plans import FAMILIES, sample_schedule, step_schedule  # noqa: E402
from rhplan.rollout import EventSpec, RolloutConfig, forecast, rollout  # noqa: E402
from paths import results  # noqa: E402

ROOT = 20261009
N_NODES = N_REGIONS = 6
T = 30
L_SCHED = 40
HPS = (1, 2, 3, 4, 6, 8, 10)
REC_HPS = (1, 2, 4, 6)
ANCHORS = tuple(range(0, T - max(HPS) + 1))
CONFIGS = {"H3b1": (3, 1), "H3b2": (3, 2), "H2b1": (2, 1), "H4b2": (4, 2)}
SIGMA_PRIOR = 0.3
TAUS = (1e-6, 1e-8, 1e-10)
PRIMES = (2147483647, 2147483629, 2147483587)


# ---------------------------------------------------------------- exact arithmetic modulo p

def rank_mod(A, p):
    A = np.array(A, dtype=np.int64) % p
    m, n = A.shape
    r = 0
    for c in range(n):
        if r == m:
            break
        nz = np.flatnonzero(A[r:, c])
        if nz.size == 0:
            continue
        i = r + int(nz[0])
        if i != r:
            A[[r, i]] = A[[i, r]]
        A[r] = (A[r] * pow(int(A[r, c]), p - 2, p)) % p
        f = A[:, c].copy()
        f[r] = 0
        rows = np.flatnonzero(f)
        if rows.size:
            A[rows] = (A[rows] - (f[rows, None] * A[r][None, :]) % p) % p
        r += 1
    return r


def solve_mod(K, Rhs, p):
    n = K.shape[0]
    A = np.hstack([K, Rhs]).astype(np.int64) % p
    for c in range(n):
        nz = np.flatnonzero(A[c:, c])
        if nz.size == 0:
            raise ZeroDivisionError("KKT matrix singular mod p")
        i = c + int(nz[0])
        if i != c:
            A[[c, i]] = A[[i, c]]
        A[c] = (A[c] * pow(int(A[c, c]), p - 2, p)) % p
        f = A[:, c].copy()
        f[c] = 0
        rows = np.flatnonzero(f)
        if rows.size:
            A[rows] = (A[rows] - (f[rows, None] * A[c][None, :]) % p) % p
    return A[:, n:]


def exact_rank(blocks):
    """blocks: dict prime -> integer matrix (same rational matrix reduced mod each prime)."""
    rs = [rank_mod(blocks[p], p) for p in PRIMES]
    return max(rs), len(set(rs)) > 1


class ExactJ:
    """Exact first-action Jacobian mod each prime, cached by active set. Tracking mode only."""

    def __init__(self, inst, cfg):
        p = _validate_config(cfg)
        if p["mode"] != "tracking":
            raise ValueError("exact Jacobians implemented for tracking mode only")
        self.inst, self.cfg = inst, cfg
        self.sys = _linear_system(inst, p, expand_plan(np.zeros((cfg.n_blocks, inst.n_regions)), cfg,
                                                       inst.n_regions))
        self.scale = round(1.0 / (2.0 * p["rho"]))
        if self.scale * 2.0 * p["rho"] != 1.0:
            raise ValueError("exact Jacobians need 1/(2 rho) to be an integer")
        self.cache = {}

    def act_rows(self, res):
        ids = []
        for key, (sl, _) in self.sys["offsets"].items():
            ids.extend(np.arange(sl.start, sl.stop)[np.asarray(res.active[key], bool).ravel()].tolist())
        return tuple(ids)

    def __call__(self, res):
        key = self.act_rows(res)
        if key not in self.cache:
            sy, N = self.sys, self.sys["N"]
            C = np.vstack([sy["A_eq"], sy["G"][list(key)]])
            K = np.block([[sy["P"], C.T], [C, np.zeros((len(C), len(C)))]])
            rhs = np.zeros((len(K), sy["d_u"]))
            rhs[:N] = -sy["dq"]
            rhs[N + sy["A_eq"].shape[0]:] = sy["dh"][list(key)]
            K[:N] *= self.scale
            rhs[:N] *= self.scale
            Ki, Ri = np.rint(K), np.rint(rhs)
            if not (np.allclose(K, Ki, rtol=0, atol=1e-12) and np.allclose(rhs, Ri, rtol=0, atol=1e-12)):
                raise ValueError("KKT system not integer after scaling")
            m = self.inst.n_actions
            self.cache[key] = {p: solve_mod(Ki.astype(np.int64), Ri.astype(np.int64), p)[:m] for p in PRIMES}
            self.cache[key]["int"] = (Ki.astype(np.int64), Ri.astype(np.int64))
        return self.cache[key]

    def rational(self, res):
        """The same first-action Jacobian as a list of rows of Fractions (exact solve over Q)."""
        ent = self(res)
        if "Q" not in ent:
            ent["Q"] = solve_rational(*ent["int"])[: self.inst.n_actions]
        return ent["Q"]


# ---------------------------------------------------------------- exact arithmetic over Q (rare windows only)

def solve_rational(K, Rhs):
    """Solve K X = Rhs over Q (K integer, nonsingular). Fraction-free Bareiss, then back-substitution."""
    n, d = K.shape[0], Rhs.shape[1]
    A = [[int(v) for v in row] for row in np.hstack([K, Rhs])]
    prev = 1
    for k in range(n - 1):
        if A[k][k] == 0:
            i = next(i for i in range(k + 1, n) if A[i][k])
            A[k], A[i] = A[i], A[k]
        piv = A[k][k]
        for i in range(k + 1, n):
            z = A[i][k]
            for j in range(k + 1, n + d):
                v = piv * A[i][j] - z * A[k][j]
                assert v % prev == 0
                A[i][j] = v // prev
            A[i][k] = 0
        prev = piv
    X = [[Fraction(0)] * d for _ in range(n)]
    for i in range(n - 1, -1, -1):
        for j in range(d):
            X[i][j] = (Fraction(A[i][n + j]) - sum((A[i][k] * X[k][j] for k in range(i + 1, n)), Fraction(0))) / A[i][i]
    return X


def null_rational(rows, ncols):
    """Basis of the null space of a Fraction matrix (list of rows), by reduced row echelon form."""
    A = [list(r) for r in rows]
    piv, r = [], 0
    for c in range(ncols):
        i = next((i for i in range(r, len(A)) if A[i][c] != 0), None)
        if i is None:
            continue
        A[r], A[i] = A[i], A[r]
        inv = 1 / A[r][c]
        A[r] = [x * inv for x in A[r]]
        for i in range(len(A)):
            if i != r and A[i][c] != 0:
                f = A[i][c]
                A[i] = [a - f * b for a, b in zip(A[i], A[r])]
        piv.append(c)
        r += 1
        if r == len(A):
            break
    basis = []
    for f in (c for c in range(ncols) if c not in piv):
        v = [Fraction(0)] * ncols
        v[f] = Fraction(1)
        for i, c in enumerate(piv):
            v[c] = -A[i][f]
        basis.append(v)
    return basis


def identified_basis_rational(Jq_list, Es):
    """Exact basis of { c in R^{d_u} : E0' c in rowspace(M_S) }, returned as a float orthonormal matrix."""
    ncol = Es[0].shape[1]
    M = []
    for Jq, E in zip(Jq_list, Es):
        src = [int(np.flatnonzero(E[:, c])[0]) if E[:, c].any() else -1 for c in range(ncol)]
        for row in Jq:
            M.append([row[i] if i >= 0 else Fraction(0) for i in src])
    N = null_rational(M, ncol)
    cur_of = [int(np.flatnonzero(Es[0][i])[0]) for i in range(Es[0].shape[0])]  # plan entry -> column
    C = null_rational([[n[c] for c in cur_of] for n in N], Es[0].shape[0]) if N else \
        [[Fraction(int(i == j)) for j in range(Es[0].shape[0])] for i in range(Es[0].shape[0])]
    if not C:
        return np.zeros((Es[0].shape[0], 0))
    Q, _ = np.linalg.qr(np.array([[float(x) for x in c] for c in C]).T)
    return Q


# ---------------------------------------------------------------- episodes

def stream(seed, *key):
    return np.random.SeedSequence(ROOT, spawn_key=(seed,) + key)


def int_seed(ss):
    return int(ss.generate_state(1, np.uint32)[0])


def make_episode(seed, family, cfg_name):
    H, b = CONFIGS[cfg_name]
    inst = generate_instance(N_NODES, N_REGIONS, seed=int_seed(stream(seed, 0)))
    cfg = ExecutorConfig(horizon=H, block_len=b, mode="tracking")
    re = np.random.default_rng(stream(seed, 1))
    start = int(re.integers(6, T - 9))
    nodes = tuple(int(v) for v in sorted(re.choice(inst.n_nodes, 2, replace=False)))
    events = (EventSpec(start, 4, nodes, 2.0),)
    rs = np.random.default_rng(stream(seed, 2, FAMILIES.index(family)))
    if family == "step":
        ref = np.asarray(inst.Phi, float) @ np.asarray(inst.s0, float)
        before = ref * rs.uniform(0.5, 1.5, ref.size)
        after = ref * rs.uniform(0.5, 1.5, ref.size)
        sched = step_schedule(before, after, int(rs.integers(4, T - 5)), L_SCHED)
    else:
        sched = sample_schedule(inst, family, L_SCHED, rs, events=events)
    assert T - 1 + (cfg.n_blocks - 1) * b < L_SCHED, "schedule would clamp"
    rcfg = RolloutConfig(n_steps=T, executor=cfg, noise=True, events=events)
    ep = rollout(inst, sched.as_plan_fn(cfg), rcfg, seed=int_seed(stream(seed, 3)))
    return inst, cfg, sched, rcfg, ep


def selections(cfg, t, Hp, R):
    """E_j (d_u x |cols|) with plan_at(t+j) = E_j theta[cols], E0 = E_0, and the current-plan columns."""
    K, b = cfg.n_blocks, cfg.block_len
    W = Hp + (K - 1) * b
    Es = []
    for j in range(Hp):
        E = np.zeros((K * R, W * R), dtype=np.int64)
        for k in range(K):
            for r in range(R):
                E[k * R + r, (j + k * b) * R + r] = 1
        Es.append(E)
    cols = np.flatnonzero(np.any(np.vstack(Es), axis=0))
    Es = [E[:, cols] for E in Es]
    cur = np.flatnonzero(np.any(Es[0], axis=0))
    return Es, cols, cur


def stack_mod(Jm_list, Es):
    return {p: np.vstack([(J[p] @ E) % p for J, E in zip(Jm_list, Es)]) for p in PRIMES}


def pin_spectrum(M, E0, rM):
    """Sines of principal angles between rowspace(E0) and rowspace(M), with U (plan-space directions)."""
    _, sv, Vt = np.linalg.svd(M)
    V = Vt[:rM].T
    S = E0 - (E0 @ V) @ V.T
    U, sines, _ = np.linalg.svd(S, full_matrices=False)
    order = np.argsort(sines)
    gap = float(sv[rM - 1] / sv[rM]) if 0 < rM < sv.size and sv[rM] > 0 else float("inf")
    return sines[order], U[:, order], gap, sv


def run_episode(task):
    seed, family, cfg_name = task
    from kkt_window import window_fit  # cvxpy import inside the worker

    t0 = time.time()
    inst, cfg, sched, rcfg, ep = make_episode(seed, family, cfg_name)
    base = dict(seed=seed, family=family, config=cfg_name, n_actions=int(inst.n_actions))
    if ep.terminated_at is not None:
        return dict(episode=dict(base, terminated_at=int(ep.terminated_at)), steps=[], windows=[])
    R, K = inst.n_regions, cfg.n_blocks
    exJ = ExactJ(inst, cfg)
    xs = [forecast(inst, t, cfg.horizon, rcfg.events) for t in range(T)]
    reps = [identify(inst, ep.states[t], xs[t], sched.plan_at(t, cfg), cfg) for t in range(T)]
    exact = [exJ(r.result) if r.status == "ok" else None for r in reps]

    steps = []
    for t, r in enumerate(reps):
        d = dict(t=t, status=r.status, n_active=int(r.n_active), d_u=int(r.d_u))
        if r.status == "ok":
            d["rank_float"] = int(r.rank_m)
            d["rank_exact"], d["prime_disagree"] = exact_rank(exact[t])
        steps.append(d)

    windows = []
    for t in ANCHORS:
        u_true = sched.plan_at(t, cfg)
        for Hp in HPS:
            w = dict(t=t, Hp=Hp)
            plans = [sched.plan_at(t + j, cfg) for j in range(Hp)]
            w["exposed"] = bool(any(np.ptp(np.stack(plans), axis=0).ravel() > 1e-12))
            if any(reps[t + j].status != "ok" for j in range(Hp)):
                w["status"] = "degenerate"
                windows.append(w)
                continue
            w["status"] = "ok"
            Es, cols, cur = selections(cfg, t, Hp, R)
            E0 = Es[0].astype(float)
            Mm = stack_mod([exact[t + j] for j in range(Hp)], Es)
            rM, dis1 = exact_rank(Mm)
            rU, dis2 = exact_rank({p: np.vstack([Mm[p], Es[0]]) for p in PRIMES})
            rK, dis3 = exact_rank({p: Mm[p][:, cur] for p in PRIMES})
            w.update(dim_theta=int(cols.size), rank_M=rM, d_exact=rM + K * R - rU, d_known=rK,
                     prime_disagree=bool(dis1 or dis2 or dis3))
            M = np.vstack([reps[t + j].J_m @ Es[j] for j in range(Hp)])
            sines, U, gap, svM = pin_spectrum(M, E0, rM)
            w["sines"] = [float(v) for v in sines]
            w["gap_M"] = gap
            for tau in TAUS:
                w[f"n_le_{tau:.0e}"] = int(np.sum(sines <= tau))

            # F at the truth (hypothetical: u = plan_at(t) at every logged state of the window)
            fr = [identify(inst, ep.states[t + j], xs[t + j], u_true, cfg) for j in range(Hp)]
            if all(r.status == "ok" for r in fr):
                Fm = {p: np.vstack([exJ(r.result)[p] for r in fr]) for p in PRIMES}
                w["rank_F_truth"], _ = exact_rank(Fm)
            else:
                w["rank_F_truth"] = None

            if Hp in REC_HPS:
                w.update(recover(inst, cfg, sched, ep, xs, reps, exJ, window_fit, t, Hp, Es, cols, sines, U,
                                 w["d_exact"], seed, family, cfg_name))
            windows.append(w)
    base["wall_s"] = round(time.time() - t0, 1)
    return dict(episode=base, steps=steps, windows=windows)


def recover(inst, cfg, sched, ep, xs, reps, exJ, window_fit, t, Hp, Es, cols, sines, U, d_exact,
            seed, family, cfg_name):
    R, K = inst.n_regions, cfg.n_blocks
    rng = np.random.default_rng(stream(seed, 4, FAMILIES.index(family), list(CONFIGS).index(cfg_name), t, Hp))
    u_true = sched.plan_at(t, cfg).ravel()
    steps = [(ep.states[t + j], xs[t + j], ep.actions[t + j], reps[t + j].result.active) for j in range(Hp)]
    uF0 = np.maximum(u_true + SIGMA_PRIOR * np.abs(u_true) * rng.standard_normal(u_true.size), 0)
    th_true = np.vstack([sched.targets[t + i] for i in range(Hp + (K - 1) * cfg.block_len)]).ravel()[cols]
    th0 = np.maximum(th_true + SIGMA_PRIOR * np.abs(th_true) * rng.standard_normal(th_true.size), 0)
    uF, rF, stF = window_fit(inst, cfg, steps, [np.eye(K * R)] * Hp, uF0)
    thS, rS, stS = window_fit(inst, cfg, steps, [E.astype(float) for E in Es], th0)
    out = dict(F_status=stF, S_status=stS, res_F=rF, res_S=rS)
    # Exactly identified current-plan functionals. row(J^0) is always inside; when the exact counts agree it is
    # the whole space (float basis of a well-separated row space). Otherwise compute the intersection over Q.
    r0 = exact_rank(exJ(reps[t].result))[0]
    if d_exact == r0:
        _, _, Vt = np.linalg.svd(reps[t].J_m)
        P_id = Vt[:r0].T
        out["id_basis"] = "row(J0)"
    else:
        P_id = identified_basis_rational([exJ.rational(reps[t + j].result) for j in range(Hp)], Es)
        if P_id.shape[1] != d_exact:
            raise AssertionError(f"rational identified dim {P_id.shape[1]} != modular d_exact {d_exact}")
        out["id_basis"] = "rational"
    P_pin = U[:, : int(np.sum(sines <= 1e-8))]

    def errs(name, u):
        e = u - u_true
        out[f"err_{name}_id"] = float(np.linalg.norm(P_id.T @ e))
        out[f"err_{name}_pin"] = float(np.linalg.norm(P_pin.T @ e))
        out[f"err_{name}_full"] = float(np.linalg.norm(e))

    errs("prior", uF0)
    if thS is not None:
        errs("S", Es[0].astype(float) @ thS)
    if uF is not None:
        errs("F", uF)
        u_hat = uF.reshape(K, R)
        fr = [identify(inst, ep.states[t + j], xs[t + j], u_hat, cfg) for j in range(Hp)]
        out["F_fit_status"] = "ok" if all(r.status == "ok" for r in fr) else "degenerate"
        if out["F_fit_status"] == "ok":
            out["rank_F_fit"], _ = exact_rank({p: np.vstack([exJ(r.result)[p] for r in fr]) for p in PRIMES})
    out["scale"] = float(np.linalg.norm(u_true))
    return out


# ---------------------------------------------------------------- summary

def summarise(results):
    eps = [r for r in results if "terminated_at" not in r["episode"]]
    lines = [f"Episodes: {len(results)} run, {len(results) - len(eps)} terminated early (excluded). "
             f"T={T}, anchors {ANCHORS[0]}..{ANCHORS[-1]}, H' in {HPS}, ROOT={ROOT}.", ""]
    steps = [s for r in eps for s in r["steps"] if s["status"] == "ok"]
    nd = sum(s["status"] != "ok" for r in eps for s in r["steps"])
    lines.append(f"Single steps: {len(steps)} ok, {nd} degenerate; float rank != exact rank on "
                 f"{sum(s['rank_float'] != s['rank_exact'] for s in steps)}; prime disagreements "
                 f"{sum(s['prime_disagree'] for s in steps)}.")
    for c in CONFIGS:
        rk = [s["rank_exact"] for r in eps if r["episode"]["config"] == c for s in r["steps"] if s["status"] == "ok"]
        du = next(s["d_u"] for r in eps if r["episode"]["config"] == c for s in r["steps"])
        lines.append(f"  {c}: single-step exact rank mean {np.mean(rk):.2f} of d_u = {du} (n = {len(rk)})")
    lines.append("")

    def per_episode(key, sel):
        """Per-episode mean of key over selected windows; returns list over episodes."""
        vals = []
        for r in eps:
            v = [w[key] for w in r["windows"] if sel(r, w) and w.get(key) is not None]
            if v:
                vals.append(float(np.mean(v)))
        return vals

    def fmt(v):
        return "-" if not v else f"{np.median(v):.2f} [{min(v):.2f}, {max(v):.2f}]"

    lines.append("Identification of the current plan (median [min, max] over episodes of the per-episode mean).")
    hdr = "| config | H' | exposure | episodes | windows | d_exact (S) | d_known (S, tail known) | rank F at truth | " \
          "n(sine<=1e-6) | n(<=1e-8) | n(<=1e-10) |"
    lines += [hdr, "|" + "---|" * 11]
    for c in CONFIGS:
        for Hp in HPS:
            for exp_ in (False, True):
                def sel(r, w):
                    return (r["episode"]["config"] == c and w["Hp"] == Hp and w["exposed"] == exp_
                            and w["status"] == "ok")
                nw = sum(sel(r, w) for r in eps for w in r["windows"])
                if not nw:
                    continue
                ne = len(per_episode("d_exact", sel))
                lines.append(f"| {c} | {Hp} | {'changes' if exp_ else 'constant'} | {ne} | {nw} | "
                             f"{fmt(per_episode('d_exact', sel))} | {fmt(per_episode('d_known', sel))} | "
                             f"{fmt(per_episode('rank_F_truth', sel))} | "
                             + " | ".join(fmt(per_episode(f'n_le_{tau:.0e}', sel)) for tau in TAUS) + " |")
    lines.append("")

    lines.append("Recovery (oracle-assisted KKT fits). Pooled over windows; err in exactly identified directions.")
    hdr = "| config | H' | exposure | windows | F infeasible | max res_F (fitted) | max err_F_id | max res_S | " \
          "max err_S_id | median err_F_pin / err_prior_pin | rank F at fit = at truth |"
    lines += [hdr, "|" + "---|" * 11]
    for c in CONFIGS:
        for Hp in REC_HPS:
            for exp_ in (False, True):
                ws = [w for r in eps if r["episode"]["config"] == c for w in r["windows"]
                      if w["Hp"] == Hp and w["exposed"] == exp_ and w["status"] == "ok" and "F_status" in w]
                if not ws:
                    continue
                fit = [w for w in ws if "err_F_id" in w]
                sfit = [w for w in ws if "err_S_id" in w]
                ratio = [w["err_F_pin"] / w["err_prior_pin"] for w in fit if w["err_prior_pin"] > 1e-9]
                same = [w for w in fit if w.get("rank_F_fit") is not None and w.get("rank_F_truth") is not None]
                lines.append(
                    f"| {c} | {Hp} | {'changes' if exp_ else 'constant'} | {len(ws)} | {len(ws) - len(fit)} | "
                    f"{max((w['res_F'] for w in fit), default=float('nan')):.1e} | "
                    f"{max((w['err_F_id'] for w in fit), default=float('nan')):.1e} | "
                    f"{max((w['res_S'] for w in sfit), default=float('nan')):.1e} | "
                    f"{max((w['err_S_id'] for w in sfit), default=float('nan')):.1e} | "
                    f"{np.median(ratio) if ratio else float('nan'):.2f} | "
                    f"{sum(w['rank_F_fit'] == w['rank_F_truth'] for w in same)}/{len(same)} |")
    return "\n".join(lines)


# ---------------------------------------------------------------- self-test against rational rank calculations

def selftest():
    """Check ranks computed over Q for seed 0, the constant schedule, and anchor t = 0.
    b=1: (rankM, rankUnion, cur) = (16,31,3), (27,42,3), (49,64,3) at H' = 4, 6, 10; b=2: (16,25,3), (27,36,3),
    (49,58,3)."""
    from ident_models import episode
    want = {1: [(16, 31, 3), (27, 42, 3), (49, 64, 3)], 2: [(16, 25, 3), (27, 36, 3), (49, 58, 3)]}
    ok = True
    for b in (1, 2):
        inst, cfg, sched, rcfg, ep = episode(0, "constant", b=b, T=30)
        exJ = ExactJ(inst, cfg)
        R, K = inst.n_regions, cfg.n_blocks
        Js = []
        for j in range(10):
            rep = identify(inst, ep.states[j], forecast(inst, j, 3, rcfg.events), sched.plan_at(j, cfg), cfg)
            Js.append(exJ(rep.result))
            assert exact_rank(Js[-1])[0] == rep.rank_m, "single-step exact rank differs from the floating-point identification rank"
        for Hp, (wm, wu, wc) in zip((4, 6, 10), want[b]):
            Es, cols, cur = selections(cfg, 0, Hp, R)
            Mm = stack_mod(Js[:Hp], Es)
            rM, _ = exact_rank(Mm)
            rU, _ = exact_rank({p: np.vstack([Mm[p], Es[0]]) for p in PRIMES})
            got = (rM, rU, rM + K * R - rU)
            print("selftest b", b, "H'", Hp, "got", got, "want", (wm, wu, wc))
            ok &= got == (wm, wu, wc)
    print("SELFTEST", "PASS" if ok else "FAIL")
    return ok


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--seeds", type=int, default=8)
    ap.add_argument("--procs", type=int, default=14)
    ap.add_argument("--out", default=results("core"))
    ap.add_argument("--only", default=None, help="seed,family,config: run one episode and print its timing")
    a = ap.parse_args()
    if a.selftest:
        sys.exit(0 if selftest() else 1)
    if a.only:
        s, f, c = a.only.split(",")
        r = run_episode((int(s), f, c))
        print(json.dumps(r["episode"]), len(r["windows"]), "windows")
        sys.exit(0)
    os.makedirs(a.out, exist_ok=True)
    tasks = [(s, f, c) for s in range(a.seeds) for f in FAMILIES for c in CONFIGS]
    t0 = time.time()
    results = []
    with Pool(a.procs) as pool:
        for i, r in enumerate(pool.imap_unordered(run_episode, tasks)):
            results.append(r)
            print(f"[{i + 1}/{len(tasks)}] {r['episode']} {time.time() - t0:.0f}s", flush=True)
    results.sort(key=lambda r: (r["episode"]["seed"], r["episode"]["family"], r["episode"]["config"]))
    json.dump(dict(root=ROOT, T=T, hps=HPS, rec_hps=REC_HPS, anchors=ANCHORS, configs=CONFIGS, results=results),
              open(os.path.join(a.out, "driver.json"), "w"))
    summary = summarise(results)
    open(os.path.join(a.out, "summary.md"), "w").write(summary + "\n")
    print(summary)
