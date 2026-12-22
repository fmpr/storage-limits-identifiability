"""Test the plan estimator, its grading and the search for lower-loss points.

Fixtures 1-7 test the estimator and its grading. Fixtures 8-12 test the SOS1 search for lower-loss points and
require gurobipy. Every fixture prints its sub-checks, and the run fails if any sub-check fails.
    python experiments/est_fixtures.py [--only 1 4 8] [--procs 12]
Fixture 7 (calibration, 200 noise draws on two windows plus the estimator and the matched comparator on the same
draws) is the slow one.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from fractions import Fraction as Fr
from multiprocessing import Pool

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [_HERE, os.path.dirname(_HERE)]

import est_fit  # noqa: E402
import est_grade as G  # noqa: E402
from est_fit import Local, NetStep, PQPStep, Window, bounded_ls, fit, oracle_fit  # noqa: E402
from est_reduce import StepQP, active_vector, region_qp  # noqa: E402
from core import selections  # noqa: E402
from exact import PQP  # noqa: E402
from episodes import analyse_step, make_episode  # noqa: E402
from rhplan.executor import execute  # noqa: E402
from rhplan.rollout import forecast  # noqa: E402

RESULTS = []


def check(fx, name, ok, **info):
    RESULTS.append(dict(fixture=fx, check=name, ok=bool(ok), **info))
    print(f"  [{'ok' if ok else 'FAIL'}] {fx}.{name} " + " ".join(f"{k}={v}" for k, v in info.items()), flush=True)


def window(cell="k0.0/12-4", seed=0, family="constant", t=0, s=0.0, arm="truth_free", Hp=G.HP, mu=G.MU, prior=None):
    inst, cfg, sched, ep, xs, noise = G.episode(seed, family, cell)
    w = G.setup_window(inst, cfg, sched, ep, xs, t, Hp)
    sigma = s * float(np.median(inst.capacity))
    a_obs = [ep.actions[t + j] + sigma * noise[t + j] for j in range(Hp)]
    if prior is None:
        pri = G.arm_priors(seed, family, t, Hp, w["cols"], int(inst.n_regions), w["theta_true"], w["persistence"])
        prior = pri[arm][0]
    return Window(w["steps"], w["Es"], a_obs, prior, mu), w, (inst, cfg, sched, ep, xs, noise)


def monotone(path):
    Ls = [p[3] for p in path]
    return all(b < a for a, b in zip(Ls, Ls[1:]))


PATHS = []


# ------------------------------------------------------------------ 1. truth start
def fx1():
    print("fixture 1: mu = 0 from the truth; mu > 0 matches the oracle-mask fit", flush=True)
    win, w, _ = window(t=0, Hp=4, mu=0.0, prior=None)
    f = fit(win, w["theta_true"])
    PATHS.append(f.path)
    rel = float(np.max(np.abs(f.theta - w["theta_true"])) / np.max(np.abs(w["theta_true"])))
    check(1, "mu0_truth_returned", rel <= 1e-6 and len(f.path) == 1, rel_err=f"{rel:.1e}", accepted=len(f.path) - 1,
          label=f.label, L=f"{f.L:.1e}")
    for arm in ("truth_centred", "truth_free"):
        win, w, _ = window(t=0, Hp=4, arm=arm)
        f = fit(win, w["theta_true"])
        PATHS.append(f.path)
        ev_o, how = oracle_fit(win, w["true_acts"])
        moved = float(np.max(np.abs(ev_o.theta - w["theta_true"])))
        dL = abs(f.L - ev_o.L) / (1.0 + ev_o.L)
        dth = float(np.max(np.abs(f.theta - ev_o.theta)) / np.max(np.abs(ev_o.theta)))
        # In both arms the estimator reaches a lower regularised loss outside the true piece. The oracle-mask fit
        # on the true piece is a feasible witness: L_est <= L_oracle.
        ok = f.L <= ev_o.L * (1 + 1e-12) and moved > 1e-6
        check(1, f"mu_pos_{arm}", ok, L_est=f"{f.L:.6e}", L_oracle=f"{ev_o.L:.6e}", dtheta_rel=f"{dth:.1e}",
              oracle_moves_off_truth=f"{moved:.2e}", oracle=how, label=f.label, accepted=len(f.path) - 1)


def two_stage_toy():
    """One step, y = (a0, a1): min 1/2 ||y - (theta1, theta2 - 2)||^2 s.t. a1 >= 0. Only a0 is observed."""
    qp = StepQP(np.eye(2), np.array([0.0, 2.0]), -np.eye(2), np.array([[0.0, -1.0]]), np.array([0.0]), 1)

    def pqp(u):
        u = np.asarray(u, float).ravel()
        return PQP(Q=[[1, 0], [0, 1]], c0=[-Fr(float(u[0])), Fr(2) - Fr(float(u[1]))], Dc=[[-1, 0], [0, -1]],
                   C=[[0, -1]], d0=[Fr(0)], Dd=[[0, 0]], obs=np.arange(1))

    return PQPStep(qp, pqp)


def fx1b():
    # The true mask has the second-stage bound active (theta2 <= 2); a prior at
    # theta2 = 3 puts the affine minimiser outside that piece with the same first action.
    win = Window([two_stage_toy()], [np.eye(2)], [np.array([1.0])], np.array([0.0, 3.0]), G.MU)
    ev, how = oracle_fit(win, [np.array([True])])
    check(1, "oracle_stays_in_its_piece", how == "region_qp" and ev.theta[1] <= 2.0 + 1e-6
          and abs(ev.theta[0] - 1.0) <= 1e-5, theta=[round(float(v), 6) for v in ev.theta], how=how, L=f"{ev.L:.2e}")


# ------------------------------------------------------------------ 2. monotone, no non-optimal acceptance
def fx2():
    print("fixture 2: monotone L on every path; no accepted candidate with a non-optimal solver status", flush=True)
    win, w, _ = window(t=12, Hp=4, s=0.01, arm="truth_free")
    f = fit(win, w["persistence"])
    PATHS.append(f.path)
    bad = [i for i, p in enumerate(PATHS) if not monotone(p)]
    check(2, "monotone_all_paths", not bad, n_paths=len(PATHS), non_monotone=bad)
    # every Clarabel solve reported as not solved, injected at the solver boundary (est_reduce.region_qp and
    # est_fit.cone_ls read `solved`), and BVLS reporting failure: nothing may be accepted
    import est_reduce
    orig = est_fit.solved, est_reduce.solved, est_fit.lsq_linear

    class Bad:
        status, x = -1, None

    def bad_lsq(A, b, **k):
        r = Bad()
        r.x = np.zeros(A.shape[1])
        return r

    est_fit.solved = est_reduce.solved = lambda status: False
    try:
        win2 = Window([toy_step() for _ in range(7)], [np.eye(1)] * 7, [np.ones(1)] * 7, np.ones(1), G.MU)
        f2 = fit(win2, np.ones(1))
        est_fit.lsq_linear = bad_lsq
        win3, w3, _ = window(t=12, Hp=4, s=0.01, arm="truth_free")
        f3 = fit(win3, w3["persistence"], max_it=3)
    finally:
        est_fit.solved, est_reduce.solved, est_fit.lsq_linear = orig
    kinds = {p[1] for p in f2.path}
    check(2, "non_optimal_never_accepted", kinds == {"start"} and f2.n_solver_fail > 0 and f2.label == "stall",
          kinds=sorted(kinds), fails=f2.fails, label=f2.label)
    k3 = [p[1] for p in f3.path]
    check(2, "bvls_failure_never_accepted", "gn" not in k3 and f3.fails.get("fail_gn", 0) > 0 and monotone(f3.path),
          kinds=k3, fails=f3.fails, label=f3.label)


# ------------------------------------------------------------------ 3. reduction vs executor, inside and outside
def fx3():
    print("fixture 3: the reduction reproduces the executor at the point, inside the piece, and differs outside "
          "exactly where a row switches", flush=True)
    rng = np.random.default_rng(3)
    worst_at, worst_in, n_out, n_switch, bad = 0.0, 0.0, 0, 0, []
    for cell in ("k0.0/12-4", "k0.003/12-6"):
        inst, cfg, sched, ep, xs, noise = G.episode(1, "step", cell)
        for t in (0, 7, 15):
            st = NetStep(inst, cfg, ep.states[t], xs[t])
            u = sched.plan_at(t, cfg).ravel()
            a0, act, res = st.execute(u)
            r, Gm = st.qp.affine(act)
            worst_at = max(worst_at, float(np.max(np.abs(r + Gm @ u - a0))))
            for _ in range(3):  # inside: tiny moves that keep the executor's mask
                u1 = u * (1 + 1e-7 * rng.standard_normal(u.size))
                a1, act1, _ = st.execute(u1)
                if np.array_equal(act1, act):
                    worst_in = max(worst_in, float(np.max(np.abs(r + Gm @ u1 - a1))))
            u2 = np.maximum(u * (1 + 0.6 * rng.standard_normal(u.size)), 0)
            for al in np.linspace(0, 1, 41)[1:]:  # outside: along the segment u -> u2
                ua = u + al * (u2 - u)
                aa, acta, _ = st.execute(ua)
                diff = float(np.max(np.abs(r + Gm @ ua - aa)))
                same = np.array_equal(acta, act)
                if same and diff > 1e-8:
                    bad.append((cell, t, round(al, 3), "same mask but differs", diff))
                if not same:
                    n_out += 1
                    n_switch += diff > 1e-8
                    r2, G2 = st.qp.affine(acta) if st.qp.affine(acta) is not None else (None, None)
                    if r2 is not None and float(np.max(np.abs(r2 + G2 @ ua - aa))) > 1e-8:
                        bad.append((cell, t, round(al, 3), "own piece's extension differs",
                                    float(np.max(np.abs(r2 + G2 @ ua - aa)))))
    check(3, "at_point", worst_at <= 1e-8, worst=f"{worst_at:.1e}")
    check(3, "inside_piece", worst_in <= 1e-8, worst=f"{worst_in:.1e}")
    check(3, "outside_differs_only_where_mask_switches", not bad and n_switch > 0,
          points_outside=n_out, extension_differs=n_switch, violations=bad[:3])


# ------------------------------------------------------------------ 4. toy coupled switch
def toy_step(w=(1.0,), b=1.0, lo=0.0):
    """One action a = max(w.theta - b, lo): min 1/2 (a - (w.theta - b))^2 s.t. a >= lo, with integer data for the exact
    classifier (w, b, lo integers)."""
    w = np.atleast_1d(np.asarray(w, float))
    qp = StepQP(np.array([[1.0]]), np.array([b]), -w[None, :], np.array([[-1.0]]), np.array([-lo]), 1)

    def pqp(u):
        u = np.asarray(u, float).ravel()
        return PQP(Q=[[1]], c0=[Fr(b) - sum(Fr(float(wi)) * Fr(float(ui)) for wi, ui in zip(w, u))],
                   Dc=[[-int(wi) for wi in w]], C=[[-1]], d0=[Fr(-lo)], Dd=[[0] * w.size], obs=np.arange(1))

    return PQPStep(qp, pqp)


class Unresolved:
    """Wrap a step so its exact classification reports 'unresolved' (forces the escape's fallback)."""

    def __init__(self, st):
        self.st, self.qp, self.m = st, st.qp, st.m

    def execute(self, u):
        return self.st.execute(u)

    def classify(self, u, h):
        return Local(status="unresolved", uncertain=[0])


def fx4():
    print("fixture 4: coupled switch, seven actions a_i = max(theta - 1, 0), observed 1, prior 1, start 1",
          flush=True)
    mu = 1e-6
    star = (7 * 2 + mu * 1) / (7 + mu)
    steps = [toy_step() for _ in range(7)]
    win = Window(steps, [np.eye(1)] * 7, [np.ones(1)] * 7, np.ones(1), mu)
    f = fit(win, np.ones(1))
    PATHS.append(f.path)
    check(4, "exact_escape_reaches_2", abs(f.theta[0] - star) <= 1e-6 and f.label != "stall",
          theta=f"{f.theta[0]:.8f}", star=f"{star:.8f}", label=f.label, kinds=[p[1] for p in f.path])
    # single flips stall here: with the classification forced unresolved and no all-flip, the stop is uncertified
    win2 = Window([Unresolved(s) for s in steps], [np.eye(1)] * 7, [np.ones(1)] * 7, np.ones(1), mu)
    f2 = fit(win2, np.ones(1), allflip=False)
    PATHS.append(f2.path)
    check(4, "single_flips_stall_uncertified", f2.label == "stall" and abs(f2.theta[0] - 1) <= 1e-9,
          theta=f"{f2.theta[0]:.6f}", label=f2.label)
    win3 = Window([Unresolved(s) for s in steps], [np.eye(1)] * 7, [np.ones(1)] * 7, np.ones(1), mu)
    f3 = fit(win3, np.ones(1), allflip=True)
    PATHS.append(f3.path)
    check(4, "all_flip_reaches_2", abs(f3.theta[0] - star) <= 1e-6, theta=f"{f3.theta[0]:.8f}", label=f3.label,
          kinds=[p[1] for p in f3.path])
    labels = {f.label, f2.label, f3.label}
    check(4, "never_local_min_at_theta_1", not any(abs(x.theta[0] - 1) < 1e-6 and x.label == "local_min_tol"
                                                     for x in (f, f2, f3)), labels=sorted(labels))
    # One action a = max(theta - 1, 0), observed 1e-5, prior and start 1. The model gain
    # (1e-10) is below CERT_TOL, but every positive move lowers L: the estimator must move, not stop at theta = 1.
    win4 = Window([toy_step()], [np.eye(1)], [np.array([1e-5])], np.ones(1), G.MU)
    f4 = fit(win4, np.ones(1))
    st4 = (1e-5 + G.MU * 0) / 1.0 + 1.0
    check(4, "no_stop_at_strict_non_minimum", f4.theta[0] > 1.0 + 5e-6 and f4.L < 1e-12,
          theta=f"{f4.theta[0]:.8f}", L=f"{f4.L:.2e}", label=f4.label)


class _ScriptWin:
    """Scalar stand-in for Window: L = 1 - theta, one step, unresolved classification. Only the loop is under test."""
    mu, p = 0.0, 1

    def evaluate(self, theta):
        th = np.atleast_1d(np.asarray(theta, float))
        return est_fit.Eval(th, 1.0 - float(th[0]), [th.copy()], [np.zeros(1, bool)], [None])

    def classify(self, ev):
        return [est_fit.Local(status="unresolved")]


def _scripted_fit(esc_rel):
    """Two GN decreases of 1e-11 from L = 1 trigger the small-decrease stop; the pre-stop escape then offers a
    relative decrease esc_rel; afterwards nothing decreases ("local_min_tol")."""
    win, gn = _ScriptWin(), iter([1e-11, 2e-11])
    calls = dict(escape=0)

    def gn_step(win_, ev, stats):
        th = next(gn, None)
        return (None if th is None else (win_.evaluate([th]), 1.0)), list(ev.acts)

    def escape(win_, ev, stats, allflip=True):
        calls["escape"] += 1
        if calls["escape"] == 1:
            return win_.evaluate([ev.theta[0] + esc_rel * ev.L]), "escape_cone"
        return None, "local_min_tol"

    saved = est_fit.gn_step, est_fit.region_step, est_fit.escape
    est_fit.gn_step, est_fit.region_step, est_fit.escape = gn_step, (lambda *a, **k: None), escape
    try:
        return est_fit.fit(win, np.zeros(1)), calls["escape"]
    finally:
        est_fit.gn_step, est_fit.region_step, est_fit.escape = saved


def fx4b():
    print("fixture 4b: the pre-stop escape is accepted only above ESC_STOP_REL", flush=True)
    f, n = _scripted_fit(5e-7)
    L2 = 1.0 - 2e-11
    check(4, "declined_pre_stop_escape", f.label == "small_decrease" and f.theta[0] == 2e-11 and f.L == L2
          and [p[1] for p in f.path] == ["start", "gn", "gn"] and n == 1 and abs(f.forgone - 5e-7) <= 1e-12,
          label=f.label, kinds=[p[1] for p in f.path], forgone=f.forgone)
    f, n = _scripted_fit(2e-6)
    check(4, "accepted_pre_stop_escape", f.label == "local_min_tol" and f.forgone is None
          and [p[1] for p in f.path] == ["start", "gn", "gn", "escape_cone"] and f.L < L2 - 1e-6 * L2,
          label=f.label, kinds=[p[1] for p in f.path], L=f"{f.L:.12f}")
    # the gate alone: equality is declined, tiny L uses its own scale, zero L has no candidate
    win, saved = _ScriptWin(), est_fit.escape
    rows = []
    try:
        for L, cand in ((1e6, 999999.0), (1e6, 999998.0), (1e-300, 1e-300 * (1 - 2e-6)), (1e-300, 1e-300 * (1 - 5e-7))):
            ev = win.evaluate([1.0 - L])
            ev.L = L
            e2 = win.evaluate([1.0 - cand])
            e2.L = cand
            est_fit.escape = lambda *a, e2=e2, **k: (e2, "escape_cone")
            out, k = est_fit.pre_stop(win, ev, {})
            rows.append((L, cand, out is not None, k))
        est_fit.escape = lambda *a, **k: (None, "local_min_tol")
        out, k = est_fit.pre_stop(win, win.evaluate([1.0]), {})
        rows.append((1.0 - 1.0, None, out is not None, k))
    finally:
        est_fit.escape = saved
    exp = [(False, "small_decrease"), (True, "escape_cone"), (True, "escape_cone"), (False, "small_decrease"),
           (False, "local_min_tol")]
    check(4, "gate_threshold", [r[2:] for r in rows] == exp and est_fit.ESC_STOP_REL * 1e6 == 1.0, rows=rows)


def fx4_all():
    fx4()
    fx4b()


# ------------------------------------------------------------------ 5. LICQ failure and kappa > 0
def fx5():
    print("fixture 5: a LICQ-failure step and a kappa > 0 step: reduction and executor agree", flush=True)
    found = None
    for cell in ("k0.0/12-4", "k0.0/12-6", "k0.003/12-4"):
        for seed in range(3):
            for fam in ("constant", "step", "event_response"):
                inst, cfg, sched, ep, xs, noise = G.episode(seed, fam, cell)
                for t in range(0, 28, 3):
                    st = NetStep(inst, cfg, ep.states[t], xs[t])
                    u = sched.plan_at(t, cfg).ravel()
                    a0, act, res = st.execute(u)
                    CA = st.qp.C[act]
                    if CA.shape[0] and np.linalg.matrix_rank(CA) < CA.shape[0]:
                        r, Gm = st.qp.affine(act)
                        found = (cell, seed, fam, t, int(CA.shape[0]), int(np.linalg.matrix_rank(CA)),
                                 float(np.max(np.abs(r + Gm @ u - a0))))
                        break
                if found:
                    break
            if found:
                break
        if found:
            break
    check(5, "licq_failure_step", found is not None and found[-1] <= 1e-8,
          case=None if found is None else found[:6], diff=None if found is None else f"{found[-1]:.1e}")
    # a region with dependent active rows: a >= 0 and a <= 0 both active (a = 0). Stationarity a + (1 - theta) - lam1 +
    # lam2 = 0 has the min-norm multiplier ((1 - theta)/2, -(1 - theta)/2), non-negative only at theta = 1; with the
    # null-space shift (lam1 + z, lam2 + z) every theta is in the piece. Observed 0.5, prior 3: optimum theta = 3.
    qp = StepQP(np.array([[1.0]]), np.array([1.0]), np.array([[-1.0]]), np.array([[-1.0], [1.0]]), np.zeros(2), 1)
    th, status = region_qp([qp], [np.eye(1)], [np.array([True, True])], [np.array([0.5])], np.array([3.0]), 1e-2)
    check(5, "dependent_region_needs_null_space", th is not None and abs(th[0] - 3.0) <= 1e-6, theta=th, status=status)
    from est_reduce import in_piece
    check(5, "in_piece_dependent", in_piece(qp, np.array([True, True]), np.eye(1), np.array([5.0]))
          and not in_piece(qp, np.array([True, False]), np.eye(1), np.array([5.0])))
    inst, cfg, sched, ep, xs, noise = G.episode(2, "event_response", "k0.003/12-4")
    worst = 0.0
    for t in range(0, 20, 4):
        st = NetStep(inst, cfg, ep.states[t], xs[t])
        u = sched.plan_at(t, cfg).ravel()
        a0, act, _ = st.execute(u)
        r, Gm = st.qp.affine(act)
        worst = max(worst, float(np.max(np.abs(r + Gm @ u - a0))))
    check(5, "kappa_3e-3", worst <= 1e-8 and cfg.node_buffer > 0, kappa=cfg.node_buffer, worst=f"{worst:.1e}")


# ------------------------------------------------------------------ 6. partial identification toy
def fx6():
    print("fixture 6: analytic partial-identification toy (one nuisance direction): z^2 uses only the identified part",
          flush=True)
    from sweep_exact_strength import profiled_information
    # theta = (c1, c2, nu); observations a1 = c1 + nu, a2 = nu: c1 identified, c2 not; F = diag(1/2, 0)
    Mq = [[Fr(1), Fr(0), Fr(1)], [Fr(0), Fr(0), Fr(1)]]
    info = profiled_information(Mq, [0, 1])
    okF = info["rank"] == 1 and np.allclose(info["F"], np.diag([0.5, 0.0]), atol=1e-15)
    check(6, "F_exact", okF, F=info["F"].tolist(), rank=info["rank"])
    w = dict(E0=np.array([[1.0, 0, 0], [0, 1.0, 0]]), c_true=np.zeros(2), F=info["F"], F_eig=info["eigvals"],
             F_basis=info["basis"])
    g1 = G.grade(w, np.array([0.3, 0.0, 0.0]), 0.1, 1.0)
    g2 = G.grade(w, np.array([0.3, 5.0, 7.0]), 0.1, 1.0)
    check(6, "z2_ignores_unidentified", abs(g1["z2"] - 4.5) < 1e-12 and abs(g2["z2"] - 4.5) < 1e-12,
          z2=(g1["z2"], g2["z2"]), expected=4.5)
    rng = np.random.default_rng(6)
    M = np.array([[1.0, 0, 1], [0, 0, 1]])
    z2 = []
    for _ in range(20000):
        n = 0.1 * rng.standard_normal(2)
        d = np.linalg.lstsq(M, n, rcond=None)[0]
        z2.append(G.grade(w, d, 0.1, 1.0)["z2"])
    check(6, "blue_chi2_1", abs(np.mean(z2) - 1) < 0.03, mean_z2=f"{np.mean(z2):.3f}")


# ------------------------------------------------------------------ 7. calibration
CAL_WINDOWS = (("k0.0/12-4", 0, "constant", 0), ("k0.003/12-6", 2, "event_response", 16))


def _cal_task(task):
    (cell, seed, fam, t), i, arm = task
    win, w, (inst, cfg, sched, ep, xs, noise) = window(cell, seed, fam, t, s=0.0, arm=arm)
    sigma = 1e-3 * float(np.median(inst.capacity))
    rng = np.random.default_rng([7, seed, t, i])
    n = sigma * rng.standard_normal((G.HP, int(inst.n_actions)))
    win.a_obs = [ep.actions[t + j] + n[j] for j in range(G.HP)]
    t0 = time.perf_counter()
    f = fit(win, win.prior)
    b_true = w["a_log"] - w["M"] @ w["theta_true"]
    th_m, ok = bounded_ls(w["M"], np.concatenate(win.a_obs) - b_true, win.prior, G.MU)
    ref = float(np.median(np.asarray(inst.Phi, float) @ np.asarray(inst.s0, float)))
    return dict(window=(cell, seed, fam, t), i=i, est=G.grade(w, f.theta, sigma, ref), label=f.label,
                matched=G.grade(w, th_m, sigma, ref) if ok else None, seconds=time.perf_counter() - t0)


def fx7(procs=12, draws=200, arm="truth_centred"):
    print(f"fixture 7: calibration, {draws} noise draws at s = 1e-3 on two windows", flush=True)
    from scipy import stats
    for cell, seed, fam, t in CAL_WINDOWS:
        win, w, (inst, cfg, sched, ep, xs, noise) = window(cell, seed, fam, t, s=0.0, arm=arm)
        sigma = 1e-3 * float(np.median(inst.capacity))
        ref = float(np.median(np.asarray(inst.Phi, float) @ np.asarray(inst.s0, float)))
        Z, z2 = [], []
        for i in range(draws):
            rng = np.random.default_rng([7, seed, t, i])
            n = sigma * rng.standard_normal((G.HP, int(inst.n_actions))).ravel()
            g = G.grade(w, w["theta_true"] + np.linalg.lstsq(w["M"], n, rcond=None)[0], sigma, ref)
            Z.append(g["z_dir"])
            z2.append(g["z2"])
        Z = np.array(Z)
        d = w["d_ex"]
        bias = np.abs(Z.mean(axis=0)) * math.sqrt(draws)  # in MC standard errors
        ev = np.linalg.eigvalsh(np.cov(Z.T)) if d > 1 else np.array([np.var(Z)])
        mp = (1 - math.sqrt(d / draws)) ** 2 * 0.85, (1 + math.sqrt(d / draws)) ** 2 * 1.15
        ks = stats.kstest(z2, "chi2", args=(d,))
        check(7, f"blue_{cell}_s{seed}_{fam}_t{t}", bias.max() < 4.0 and ev.min() > mp[0] and ev.max() < mp[1]
              and ks.pvalue > 0.01, d_ex=d, max_bias_mcse=f"{bias.max():.2f}",
              cov_eig=f"{ev.min():.2f}-{ev.max():.2f}", mp_band=f"{mp[0]:.2f}-{mp[1]:.2f}", ks_p=f"{ks.pvalue:.3f}")
    t0 = time.time()
    tasks = [(cw, i, arm) for cw in CAL_WINDOWS for i in range(draws)]
    with Pool(procs) as p:
        res = p.map(_cal_task, tasks, chunksize=1)
    wall = time.time() - t0
    for cw in CAL_WINDOWS:
        rs = [r for r in res if tuple(r["window"]) == cw]
        d = rs[0]["est"].get("z_dir") and len(rs[0]["est"]["z_dir"])
        ze = np.array([r["est"]["z2"] for r in rs])
        zm = np.array([r["matched"]["z2"] for r in rs if r["matched"]])
        labels = {}
        for r in rs:
            labels[r["label"]] = labels.get(r["label"], 0) + 1
        check(7, f"report_{cw[0]}_s{cw[1]}_{cw[2]}_t{cw[3]}", True, arm=arm, d_ex=d,
              est_median_z2_over_d=f"{np.median(ze) / d:.3f}", matched_median_z2_over_d=f"{np.median(zm) / d:.3f}",
              est_mean_z2_over_d=f"{np.mean(ze) / d:.3f}", matched_mean_z2_over_d=f"{np.mean(zm) / d:.3f}",
              labels=labels, cpu_s=f"{sum(r['seconds'] for r in rs):.0f}")
    check(7, "timing", True, runs=len(res), wall_s=f"{wall:.0f}", procs=procs)


# ------------------------------------------------------------------ 8-12: better-point search (KKT-MIQP)
def small_steps(n, R, seed, fam, ts, kappa=0.0, scale=1.0):
    reg = dict(rho=0.01, band_rel=0.02, spread=1.0, edge_prob=None, recovery=False, kappa=kappa)
    inst, cfg, sched, rcfg, ep = make_episode(seed, fam, "H3b1", "tracking", n, R, False, reg)
    out = []
    for t in ts:
        if t >= ep.actions.shape[0]:  # terminated episodes keep their valid prefix
            continue
        x = forecast(inst, t, cfg.horizon, rcfg.events)
        out.append((NetStep(inst, cfg, ep.states[t], x), scale * sched.plan_at(t, cfg).ravel(), inst, cfg, t))
    return out


def alt_multipliers(st, act, res):
    """True if the executor's active rows are dependent and another valid (non-negative) multiplier exists."""
    from est_reduce import KEYS
    idx = np.flatnonzero(act)
    CA = st.qp.C[idx]
    U, sv, Vt = np.linalg.svd(CA.T, full_matrices=True)
    k = int(np.sum(sv > 1e-10 * max(1.0, sv[0])))
    if k == idx.size:
        return False
    lam = np.concatenate([res.multipliers[key].ravel() for key in KEYS])[idx]
    for v in Vt[k:]:
        pos, neg = v > 1e-12, v < -1e-12
        t_hi = np.min(lam[neg] / -v[neg]) if neg.any() else np.inf  # lam + t v >= 0 for t in [t_lo, t_hi]
        t_lo = -np.min(lam[pos] / v[pos]) if pos.any() else -np.inf
        if t_hi - t_lo > 1e-9:
            return True
    return False


F8_DEPENDENT = ((0.0, 6, 3, 2, "step", 3.0, (18, 20)), (0.0, 6, 3, 3, "step", 3.0, (2, 4)),
                (3e-3, 6, 3, 3, "step", 3.0, (2, 4, 6, 12)))


def fx8():
    print("fixture 8: MIQP at fixed theta reproduces the executor (actions and levels, whole horizon)", flush=True)
    from est_miqp import MIQP, recheck
    from est_reduce import KEYS
    cover = {k: False for k in KEYS}
    stage = set()
    dependent, alt = 0, 0
    kappas = set()
    worst, n, wrong, timeouts, unsolved = 0.0, 0, [], [], []
    cases = [(kappa, nn, R, seed, "step", scale, (2, 9)) for kappa in (0.0, 3e-3) for (nn, R) in ((4, 2), (5, 2), (6, 3))
             for seed in range(3) for scale in (0.3, 1.0, 3.0)] + list(F8_DEPENDENT)
    for kappa, nn, R, seed, fam, scale, ts in cases:
        for st, u, inst, cfg, t in small_steps(nn, R, seed, fam, ts, kappa, scale):
            a0, act, res = st.execute(u)
            CA = st.qp.C[act]
            dep = bool(CA.shape[0] and np.linalg.matrix_rank(CA) < CA.shape[0])
            win = Window([st], [np.eye(u.size)], [a0], u, G.MU)
            mq = MIQP([st.qp], win.Es, win.a_obs, win.prior, G.MU, fix_theta=u)
            sol = mq.solve(time_limit=60)
            solved_any = sol["sol_count"] > 0
            if not solved_any:
                timeouts.append((nn, R, seed, scale, t, kappa, sol["status"]))
            else:
                rc = recheck(win, mq, sol, 1e-6)
                n += 1
                worst = max(worst, rc["d_actions"], rc["d_levels"])
                if not rc["ok"]:
                    wrong.append((nn, R, seed, scale, t, rc["d_actions"], rc["cert"]))
            if not solved_any:
                unsolved.append((nn, R, seed, scale, t, kappa))
            for k in KEYS:
                if res.active[k].any():
                    cover[k] = True
                    stage.update(int(h) for h in np.flatnonzero(res.active[k].any(axis=1)))
            if dep and solved_any:
                dependent += 1
                alt += alt_multipliers(st, act, res)
            kappas.add(cfg.node_buffer)
    check(8, "fixed_theta_matches_executor", not wrong and not unsolved and worst <= 1e-7, solves=n,
          worst=f"{worst:.1e}", wrong=wrong[:3], unsolved=unsolved[:3])
    check(8, "coverage", all(cover.values()) and len(stage) >= 2 and alt > 0 and len(kappas) == 2,
          families=cover, stages=sorted(stage), dependent_steps=dependent, with_alternative_multipliers=alt,
          kappas=sorted(kappas))
    check(8, "timeouts_reported", True, n=len(timeouts), cases=timeouts[:4])


def toy_window(prior, mu, a_obs, ws, bs):
    steps = [toy_step(w, b) for w, b in zip(ws, bs)]
    p = len(ws[0])
    return Window(steps, [np.eye(p)] * len(steps), [np.array([a]) for a in a_obs], np.asarray(prior, float), mu)


def exhaustive(win):
    """Global minimum over all mask combinations (each piece closure solved exactly)."""
    import itertools
    best = None
    for combo in itertools.product((False, True), repeat=len(win.steps)):
        acts = [np.array([c]) for c in combo]
        th, status = region_qp([s.qp for s in win.steps], win.Es, acts, win.a_obs, win.prior, win.mu)
        if th is None:
            continue
        L = win.evaluate(th).L
        if best is None or L < best[0]:
            best = (L, th, combo)
    return best


def fx9():
    print("fixture 9: tiny window, exhaustive over its pieces; the best solution needs other masks than the start",
          flush=True)
    from est_miqp import better_point_search
    # a_j = max(w_j . theta - b_j, 0), theta in R^2: two basins
    ws = [(1, 1), (1, -1), (-1, 1), (2, 1)]
    bs = [2, 0, 0, 3]
    a_obs = [2.0, 0.0, 1.5, 4.0]
    win = toy_window([0.2, 0.2], 1e-3, a_obs, ws, bs)
    ex = exhaustive(win)
    poor = np.array([0.2, 0.2])
    ev = win.evaluate(poor)
    # the bound is checked here only as a test of the formulation on an exhaustively solved toy; it is never a verdict
    out = better_point_search(win, poor, time_limit=60, stop_early=False)  # the toy's optimum, not the first better point
    okU = abs(out["U"] - ex[0]) <= 1e-6 * (1 + ex[0])
    B = out["B_diagnostic"]
    okB = B is not None and abs(B - ex[0]) <= 1e-6 * (1 + ex[0])
    check(9, "sos1", okU and okB and out["verdict"] == "better_point",
          exhaustive=f"{ex[0]:.6f}", start_L=f"{ev.L:.4f}", U=f"{out['U']:.6f}", B=f"{B:.6f}",
          verdict=out["verdict"], start_masks=[bool(a[0]) for a in ev.acts], best_masks=list(ex[2]))


def fx10():
    print("fixture 10: mu = 0 reproduces a logged action; scalar affine piece with the production mu", flush=True)
    from est_miqp import MIQP, recheck
    for (nn, R, seed) in ((5, 2, 0), (6, 3, 1)):
        (st, u, inst, cfg, t), = small_steps(nn, R, seed, "constant", (4,))
        a0, act, res = st.execute(u)
        win = Window([st], [np.eye(u.size)], [a0], np.zeros(u.size), 0.0)
        mq = MIQP([st.qp], win.Es, win.a_obs, win.prior, 0.0)
        sol = mq.solve(time_limit=120)
        ok = sol["sol_count"] > 0
        if ok:
            ev = win.evaluate(sol["theta"])
            d = float(np.max(np.abs(ev.a0[0] - a0)))
            ok = d <= 1e-6 and sol["obj"] <= 1e-10
        check(10, f"mu0_reproduces_action_n{nn}", ok, status=sol["status"], obj=sol.get("obj"),
              d_action=None if not sol["sol_count"] else f"{d:.1e}", runtime=f"{sol['runtime']:.1f}")
    # scalar affine piece a = c theta (one never-binding bound row a >= -100), c = sqrt(mu): the ridge moves the optimum
    # halfway to the prior. Matching c^2 to mu makes the test sensitive to omission of the ridge term.
    mu = G.MU
    c, y, prior = math.sqrt(mu), 1e-3, 0.0
    st = StepQP(np.array([[1.0]]), np.array([0.0]), np.array([[-c]]), np.array([[-1.0]]), np.array([100.0]), 1)
    mq = MIQP([st], [np.eye(1)], [np.array([y])], np.array([prior]), mu)
    mq.model.Params.MIPGap = 0.0
    sol = mq.solve(time_limit=30, gap_abs=1e-16)
    star = (c * y + mu * prior) / (c * c + mu)
    f = lambda th: (c * th - y) ** 2 + mu * (th - prior) ** 2  # noqa: E731
    zero_res = mu * (y / c - prior) ** 2
    # theta to 1e-4 relative: the loss is flat to 1e-15 within 5e-5 of theta* (Gurobi returns 0.5000255); the test is
    # ridge (0.5) against no ridge (1.0)
    check(10, "scalar_affine", abs(sol["theta"][0] - star) <= 1e-4 * star and abs(sol["obj"] - f(star)) <= 1e-8 * f(star)
          and sol["obj"] < zero_res, theta=f"{sol['theta'][0]:.8f}", star=f"{star:.8f}", loss=f"{sol['obj']:.6e}",
          formula_loss=f"{f(star):.6e}", zero_res_penalty=f"{zero_res:.6e}")


def fx11():
    print("fixture 11: MIQP fixed to the true masks, with noise, both kappas: equals the oracle-mask fit", flush=True)
    from est_miqp import MIQP, theta_box
    for cell in ("k0.0/12-4", "k0.003/12-4"):
        win, w, _ = window(cell, 0, "step", 4, Hp=4, s=0.01, arm="truth_free")
        ev_o, how = oracle_fit(win, w["true_acts"])
        lb, ub = theta_box(win.prior, win.mu, ev_o.L * (1 + 1e-6))
        mq = MIQP([s.qp for s in win.steps], win.Es, win.a_obs, win.prior, win.mu, lb=lb, ub=ub,
                  fix_acts=w["true_acts"])
        # tolerances: the ridge curvature is mu = 1e-6, so simplex optimality leaves ~1e-6 in weak theta directions
        mq.model.Params.Method = 1  # dual simplex: barrier stops 1e-5 outside the piece here, status 2 or 13
        sol = mq.solve(time_limit=120)
        ev_m = win.evaluate(sol["theta"])
        dL = abs(ev_m.L - ev_o.L) / (1 + ev_o.L)
        da = max(float(np.max(np.abs(a - b))) for a, b in zip(ev_m.a0, ev_o.a0))
        id_err = float(np.max(np.abs(w["F_basis"].T @ (w["E0"] @ (sol["theta"] - ev_o.theta)))))
        dth = float(np.max(np.abs(sol["theta"] - ev_o.theta)) / np.max(np.abs(ev_o.theta)))
        check(11, cell.replace("/", "_"), dL <= 1e-7 and da <= 1e-6 and id_err <= 1e-5 and dth <= 1e-5, oracle=how,
              dL_rel=f"{dL:.1e}", d_actions=f"{da:.1e}", d_theta_identified=f"{id_err:.1e}", d_theta_rel=f"{dth:.1e}",
              gurobi_vs_exec=f"{abs(sol['obj'] - ev_m.L):.1e}")


def small_window(n, R, seed, fam, t, Hp, kappa=0.0, s=0.0, prior_scale=1.1, mu=G.MU):
    reg = dict(rho=0.01, band_rel=0.02, spread=1.0, edge_prob=None, recovery=False, kappa=kappa)
    inst, cfg, sched, rcfg, ep = make_episode(seed, fam, "H3b1", "tracking", n, R, False, reg)
    xs = [forecast(inst, k, cfg.horizon, rcfg.events) for k in range(int(ep.actions.shape[0]))]
    w = G.setup_window(inst, cfg, sched, ep, xs, t, Hp)
    a_obs = [ep.actions[t + j] for j in range(Hp)]
    return Window(w["steps"], w["Es"], a_obs, prior_scale * w["theta_true"], mu), w


def fx12():
    print("fixture 12: MIP start accepted when complete, rejected when broken; fallback upper bound then", flush=True)
    from est_miqp import MIQP, better_point_search, theta_box
    from est_reduce import KEYS
    win, w = small_window(5, 2, 0, "step", 3, 2)
    theta = w["theta_true"]
    out = better_point_search(win, theta, time_limit=30)
    check(12, "complete_start_accepted", out["start_passed"] and out["start"] == "accepted",
          start=out["start"], verdict=out["verdict"], U=out["U"], L_loc=out["L_loc"])
    # broken start (actions shifted: primal and stationarity rows fail), passed without the pre-check
    ev = win.evaluate(theta)
    lb, ub = theta_box(win.prior, win.mu, ev.L)
    mq = MIQP([s.qp for s in win.steps], win.Es, win.a_obs, win.prior, win.mu, lb=lb, ub=ub)
    ys = [h.a.ravel() + 0.05 for h in ev.handles]
    lams = [np.concatenate([h.multipliers[k].ravel() for k in KEYS]) for h in ev.handles]
    sls = [np.maximum(s.qp.d - s.qp.C @ y, 0) for s, y in zip(win.steps, ys)]
    chk = mq.check(theta, ys, lams, sls)
    mq.set_start(theta, ys, lams, sls)
    mq.model.Params.NodeLimit = 0
    mq.model.Params.Heuristics = 0
    sol = mq.solve(time_limit=5)
    U = ev.L if sol["sol_count"] == 0 else min(ev.L, sol["obj"])
    check(12, "broken_start_rejected_fallback_used", (not chk["ok"]) and sol["start"] == "rejected"
          and sol["sol_count"] == 0 and U == ev.L, precheck_ok=chk["ok"], start=sol["start"],
          sol_count=sol["sol_count"], msgs=sol.get("start_msgs"))
    # better_point_search's policy: no validated incumbent -> U is the independently evaluated local loss
    mq2 = better_point_search(win, theta, time_limit=30, start=False)
    check(12, "fallback_policy", mq2["U"] <= mq2["L_loc"] and (mq2["sol_count"] > 0 or mq2["U"] == mq2["L_loc"]),
          U=mq2["U"], L_loc=mq2["L_loc"], sol_count=mq2["sol_count"], verdict=mq2["verdict"])


def fx1_all():
    fx1()
    fx1b()


FIXTURES = {1: fx1_all, 2: fx2, 3: fx3, 4: fx4_all, 5: fx5, 6: fx6, 7: fx7, 8: fx8, 9: fx9, 10: fx10, 11: fx11, 12: fx12}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", type=int, nargs="*", default=list(FIXTURES))
    ap.add_argument("--procs", type=int, default=12)
    ap.add_argument("--draws", type=int, default=200)
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    t0 = time.time()
    for k in a.only:
        t1 = time.time()
        if k == 7:
            fx7(a.procs, a.draws)
        else:
            FIXTURES[k]()
        print(f"  fixture {k}: {time.time() - t1:.0f} s", flush=True)
    n_ok = sum(r["ok"] for r in RESULTS)
    print(f"\n{n_ok}/{len(RESULTS)} checks passed over fixtures {a.only} ({time.time() - t0:.0f} s)")
    if a.json:
        json.dump(RESULTS, open(a.json, "w"), indent=1, default=str)
    sys.exit(0 if n_ok == len(RESULTS) else 1)
